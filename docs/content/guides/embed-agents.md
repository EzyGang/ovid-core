# Embed and expose agents

An `OvidAgent[Deps, Output]` is an application component, not a process model. Build it once, then choose how callers reach it. Direct calls and every built-in transport preserve the same model routing, extensions, policy, normalized history, events, and results.

## Pattern 1: in-process service

Put a constructed agent in an application class when business code must not know the construction details:

```python
class ReleaseAdvisor:
    def __init__(self, agent: OvidAgent[AppDeps, Answer]) -> None:
        self._agent = agent

    async def advise(
        self,
        request: ReleaseRequest,
        *,
        deps: AppDeps,
        messages: tuple[AgentMessage, ...] = (),
    ) -> RunResult[Answer] | DeferredRunResult:
        prompt = request.to_prompt()

        return await self._agent.run(
            prompt,
            deps=deps,
            messages=messages,
            conversation_id=request.conversation_id,
        )
```

This is the smallest connection method. The wrapper owns domain prompts. Ovid owns agent runtime values.

This method needs no transport or storage dependency.

Build the router, factory, and agent at application startup. Do not rebuild the agent for every request unless its immutable definition actually changes.

## Pattern 2: CLI or worker

A command or queue worker can load history, invoke the agent, and persist new normalized messages explicitly:

```python
messages = await store.load(job.conversation_id)
result = await agent.run(
    job.prompt,
    deps=deps,
    messages=messages,
    conversation_id=job.conversation_id,
)
await store.append(result.conversation_id, result.messages)
```

Use `MessageCodec` in a durable `ConversationStore`. Keep job acknowledgment and transaction policy in the application.

The application decides if it repeats a completed run after an acknowledgment failure.

Use the stdio server for child-process discovery and commands. Do not create a different line protocol.

## Pattern 3: native HTTP and SSE

Install the server profile:

```bash
uv add 'ovid-core[server]'
```

Register the agent with explicit authorization and dependency construction:

```python
from ovid_core.server.app import create_agent_app
from ovid_core.server.contracts import (
    AgentRegistration,
    AuthorizationResult,
    RequestContext,
)
from ovid_core.server.models import ServerConfig


async def authorize(
    context: RequestContext,
    resource_id: str,
) -> AuthorizationResult:
    principal = await auth_service.authenticate(context.get_header('authorization'))

    if principal is None or not await principal.can_run(resource_id):
        return AuthorizationResult(allowed=False)

    conversation_id = context.conversation_id
    allowed = conversation_id is None or await owners.claim(conversation_id, principal.id)
    return AuthorizationResult(allowed=allowed, principal=principal.id)


async def dependencies(
    context: RequestContext,
    authorization: AuthorizationResult,
) -> AppDeps:
    if authorization.principal is None:
        raise PermissionError

    return await dependency_factory.for_principal(authorization.principal)


app = create_agent_app(
    agents=(
        AgentRegistration(
            id='release-advisor',
            description='Assess release risk from repository evidence.',
            agent=agent,
            dependencies=dependencies,
        ),
    ),
    authorize=authorize,
    config=ServerConfig(
        host='127.0.0.1',
        port=8000,
        max_concurrency=32,
        allowed_origins=('https://app.example.test',),
    ),
    store=store,
)
```

`owners` is a service of your application, because the server does not store who owns a conversation.
Without this check, a user who knows the ID of a conversation can continue it.
[Authorization and dependencies](../api/server.md#authorization-and-dependencies) describes the rule for `claim`.

Run it from an application entry point:

```python
from ovid_core.server.app import serve

serve(app, config=ServerConfig(host='127.0.0.1', port=8000))
```

The app exposes:

- `GET /health` gives process health.
- `GET /ready` gives optional dependency readiness.
- `POST /agents/{agent_id}/events` returns an SSE stream with a final result.
- `DELETE /agents/{agent_id}/runs/{run_id}` requests cancellation of a run that belongs to the authorized principal.

Native HTTP runs use an SSE stream rather than a separate synchronous JSON endpoint.
The `run_started` event contains a server-generated run ID of type `RunId`.

1. Read the run ID from the `run_id` field in `run_started`.
2. Send a cancellation request to `DELETE /agents/{agent_id}/runs/{run_id}` with the run ID.

The authorizer must return a stable, non-`None` authorized principal for cancellation.
The server returns a bodyless HTTP 204 response to an authorized cancellation request.
The original SSE stream delivers the terminal cancellation result asynchronously.
Unauthorized callers and callers without a principal receive HTTP 403.

The server also returns HTTP 204 for these targets without changing another run:

- A stale run ID.
- A completed run.
- A run that belongs to another authorized principal.
- A run for another agent.

### What the server does for you

For every run, the shared runtime uses this sequence:

1. The runtime validates the content type and body size.
2. The runtime applies global and agent concurrency limits, and starts the smaller of the server run timeout and the agent timeout.
3. The runtime creates or accepts the conversation ID.
4. The runtime authorizes the agent ID and the conversation ID.
5. The runtime loads normalized history from the optional store.
6. The runtime constructs typed dependencies after authorization.
7. The runtime streams the registered agent.
8. The runtime stores new messages before emitting `run_completed`, or `run_deferred` for a paused run.
9. The runtime emits the final `run_result` after `run_completed` or `run_deferred`.

Cancellation or failure before durable completion produces at most one `run_failed` event before `server_error`.
The runtime does not emit `run_completed` or `run_deferred` for cancellation or failure before durable completion.
Failures before streaming starts produce only `server_error`.
The server removes sensitive source details from transport errors.

The server does not supply user authentication, a database, TLS termination, principal rate limits, or deployment configuration.

The application and its infrastructure supply these functions.

## Pattern 4: stdio host

Use stdio when a parent process manages the agent host and wants a versioned request/response protocol:

```python
from ovid_core.server.stdio import create_stdio_server

server = create_stdio_server(
    agents=registrations,
    authorize=authorize,
    commands=commands,
    config=server_config,
    store=store,
    startup=startup,
    shutdown=shutdown,
)
await server.run()
```

The client first sends an `initialize` request to discover agents and commands. A `run` request yields zero or more event responses followed by one run result. Registered commands execute application handlers outside the agent loop but through the same authorization boundary.

[Serve a local application](serve-a-local-application.md) shows a complete server with ready-made commands for sign-in, background tasks and MCP servers.

To send an event while no run is active, give a `ServerEventHub` as `events` and call its `publish` method.
[Server event hub](../api/server.md#server-event-hub) describes the event responses.

Use this for desktop applications, local harness workers, or language-neutral process supervision. Use direct Python calls when no process boundary exists.

## Pattern 5: AG-UI frontend

Install the AG-UI profile:

```bash
uv add 'ovid-core[server-ag-ui]'
```

```python
from ovid_core.server.ag_ui import create_ag_ui_app

app = create_ag_ui_app(
    agents=registrations,
    authorize=authorize,
    config=server_config,
    store=store,
)
```

The app exposes `POST /agents/{agent_id}` with AG-UI streaming.

The server controls system prompts, tools, context, resume state, forwarded properties, run IDs, and stored history.

The server rejects client control of these values. A client thread ID maps to an Ovid conversation ID.

AG-UI requires agents from `DefaultAgentCompiler`. Use native HTTP/SSE for a runtime-independent Ovid transport.

## Persistence choices

`ConversationStore` provides `load` and `append`. `ConversationHistoryStore` adds `commit` for stores that preserve compacted active history.

This keeps SQLite, PostgreSQL, object storage, event logs, and encrypted stores as application choices.

A durable store should decide:

- Transaction and duplicate-write behavior.
- Ordering guarantees.
- Retention and truncation.
- Tenant separation.
- Storage encryption.
- Authorization outside the server load, append, and commit operations.

Store the output from `MessageCodec.encode(message)`. Do not make a second normalized schema.

Do not store the Pydantic AI message object.

## Request-scoped dependencies

The registered `DependenciesFactory` is the bridge from transport identity to agent dependencies. It runs after authorization and may create tenant-scoped repositories, API clients, feature flags, or audit sinks.

Keep secrets inside those services rather than placing them in prompts, `RunResult.metadata`, or `AuthorizationResult.principal`. The request context's repr deliberately excludes headers.

## Parent and subagent workflows

For an orchestrator that calls several Ovid agents, create one root tracker:

```python
tracker = UsageTracker(limits=workflow_limits)

plan = await planner.run(prompt, deps=deps, usage_tracker=tracker.create_child())
review = await reviewer.run(
    render_review_prompt(plan.output),
    deps=deps,
    usage_tracker=tracker.create_child(),
)
```

Each result reports its own messages and usage. The root tracker applies workflow limits and reports combined usage.

Pass normalized output or application DTOs between agents. Do not pass upstream runtime objects.

## Observability

By default, `ObservabilityConfig(enabled='auto')` instruments an agent when the application installed an OpenTelemetry tracer provider before it built the agent.

Core maps the instrumentation settings. Core does not install a global exporter.

By default, observability excludes content.

Set `include_content=True` only when the configured telemetry destination is safe for model request and response content.

[Observe agents](observability.md) describes traces, failure events, and logs.

## Composition-root example

A maintainable application keeps construction in one place:

```python
@dataclass(frozen=True)
class Runtime:
    advisor: OvidAgent[AppDeps, Answer]
    store: ConversationStore


async def build_runtime(settings: ApplicationSettings) -> Runtime:
    config = settings.to_ovid_config()
    agent_factory = AgentFactory(
        config=config,
        provider_api_key=settings.provider_api_key,
        credential_resolver=settings.credential_resolver,
    )
    advisor = await agent_factory.build(release_advisor_definition())

    return Runtime(advisor=advisor, store=build_store(settings.database))
```

You do not need a global agent registry.

Tests can supply a different model factory, compiler, dependency value, store, or constructed agent.

## Rebuild an agent after a change

A long-lived application can get new settings or a new login while a server runs.
`create_rebuilding_agent` builds a new agent for the next run, and the active runs keep the old one:

```python
from ovid_core import AgentFactory
from ovid_core.rebuilding import AgentBuild, RebuildRules, create_rebuilding_agent


async def build_advisor(settings: ApplicationSettings) -> AgentBuild[ApplicationSettings, None, str]:
    connections = await open_connections(settings)
    agent = await AgentFactory(config=settings.to_ovid_config()).build(advisor_definition(connections))

    return AgentBuild(configuration=settings, agent=agent, close=connections.aclose)


advisor = await create_rebuilding_agent(RebuildRules(load=load_settings, build=build_advisor))
try:
    await advisor.agent.run('Review the plan.', deps=None)
finally:
    await advisor.close()
```

Register `advisor.agent` in a server as each other agent.
The configuration must contain each value that decides about the build, for example the revision of the stored login.
[Agent that follows a configuration](../api/agents.md#agent-that-follows-a-configuration) describes all rules.

## Choosing the boundary

- Start in process.
- Add persistence when history outlives the call.
- Add stdio or HTTP only when another process needs access.
- Add AG-UI only for an AG-UI client.
- Keep application authorization, dependency construction, and deployment policy outside the agent definition.

The agent stays the same as the application grows around it.
