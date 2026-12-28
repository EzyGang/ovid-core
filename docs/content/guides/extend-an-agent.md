# Extend an agent

Your application owns Ovid extensions. The compiler adapts the extensions when it makes the runtime.

Use these extension types:

- Use `BaseTool` for one operation.
- Use `BaseToolset` for dynamic tools or lifecycle.
- Use `BaseToolHook` for common tool behavior.
- Use `BaseCapability` to combine instructions, tools, toolsets, hooks, and model settings.
- Use built-in capabilities for provider features, Agent Skills, or MCP.

## Create a typed tool

```python
from pathlib import Path

from pydantic import Field

from ovid_core.models import BaseModel
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolApproval, ToolResult


class ReadTextArgs(BaseModel):
    path: Path
    max_characters: int = Field(default=20_000, ge=1, le=100_000)


class ReadTextTool(BaseTool['AppDeps', ReadTextArgs, ToolResult]):
    id = 'read_text'
    description = 'Read a UTF-8 text file from the workspace.'
    args_type = ReadTextArgs
    result_type = ToolResult
    approval = ToolApproval(
        required=True,
        reason='Reading a workspace file requires caller approval.',
    )
    timeout_seconds = 10

    async def execute(
        self,
        context: ToolExecutionContext['AppDeps'],
        arguments: ReadTextArgs,
    ) -> ToolResult:
        text = await context.run.deps.files.read_text(arguments.path)

        return ToolResult(
            content=text[:arguments.max_characters],
            metadata={'path': str(arguments.path)},
        )
```

The Pydantic AI adapter:

1. The adapter publishes the argument schema to the model.
2. The adapter validates model arguments as `ReadTextArgs`.
3. The adapter sends run dependencies and identities through `ToolExecutionContext`.
   The tool can send progress to the stream with `await context.report_progress(...)` and its own events with `await context.emit(...)`.
4. The adapter applies approval and timeout policy.
5. The tool hooks run before and after the call.
6. The adapter validates the returned `ToolResult`.
7. The adapter converts the result to upstream tool-return content.
8. The adapter returns validation, execution, and timeout failures to the model as tool results.

The adapter does not convert cancellation to a tool result.

### Report a tool failure

Raise `ToolExecutionError` when the call cannot succeed.
Raise `ToolRetryError` when the model can correct the arguments and call the tool again.

```python
from ovid_core.errors import ToolExecutionError, ToolRetryError


async def execute(self, context, arguments):
    if not arguments.path.is_relative_to(context.run.deps.workspace):
        raise ToolRetryError('path must be inside the workspace')
    try:
        text = await context.run.deps.files.read_text(arguments.path)
    except FileNotFoundError as error:
        raise ToolExecutionError(f'file not found: {arguments.path}') from error
    ...
```

The model receives the exception text as the tool result, and the run continues.
The text also goes into the stored conversation history.
Do not put secret values in the text.

A different exception also becomes a tool result, with the exception type and text.
`AgentRetryPolicy` sets the retry budget, the maximum text length, and the `tool_failures='raise'` mode that stops the run.
Refer to [Tool failure results](../api/extensions.md#tool-failure-results) for the full rules.

Each tool declares its default approval value.
A tool that requires approval pauses the run, and the run returns a `DeferredRunResult`.
The application approves or denies the call in a resume run, as [Deferred runs](../api/agents.md#deferred-runs) shows.
A tool can also raise `ToolApprovalRequired` or `ToolDeferred` to pause the run at run time.
Set `AgentDefinition.tool_approval` to replace every Ovid tool default for one agent.
For example, `ToolApproval(required=False)` removes approval pauses for all Ovid tools.
Other workspace and tool checks still apply.
For approval modes and rules, give the agent a [permission policy](control-permissions.md), and tell it with `describe_access` what a call reaches.

## Bundle it in a capability

```python
from ovid_core.capabilities.base import BaseCapability, CapabilityContributions

files_capability = BaseCapability['AppDeps'](
    id='workspace-files',
    description='Read approved text files from the current workspace.',
    contributions=CapabilityContributions(
        instructions=(
            'Use workspace file tools only when the answer depends on local content.',
        ),
        tools=(ReadTextTool(),),
    ),
)
```

Add it to the definition:

```python
AgentDefinition[AppDeps, Answer](
    model=ModelRef(name='primary'),
    deps_type=AppDeps,
    output_type=Answer,
    capabilities=(files_capability,),
)
```

A capability is an explicit composition unit. It does not discover plugins or mutate a global registry. Diagnostics record its ID and the tools, hooks, and instructions it contributes.

## Add dynamic instructions and model settings

An instruction can be a callable source instead of a string.
The adapter calls each source before each model request, with the Ovid `RunContext` of that request.
Use a source for facts that the application knows only at run time, such as the current date and working directory:

```python
from datetime import date

from ovid_core.capabilities import BaseCapability, CapabilityContributions, CapabilityModelSettings
from ovid_core.runtime.context import RunContext


def environment(context: RunContext[AppDeps]) -> str:
    return f'Today is {date.today().isoformat()}. The working directory is {context.deps.workspace}.'


def later_steps(context: RunContext[AppDeps]) -> CapabilityModelSettings | None:
    if context.run_step < 5:
        return None

    return CapabilityModelSettings(values={'temperature': 0.2})


runtime_context = BaseCapability[AppDeps](
    id='runtime-context',
    contributions=CapabilityContributions(
        instructions=('Use these runtime facts.', environment),
        model_settings=later_steps,
    ),
)
```

These rules apply:

- An instruction source can be synchronous or asynchronous.
- An instruction source that returns `None` adds no text to that request.
- A model-settings source is synchronous and applies only to the requests where it returns settings.
- `RunContext.run_step` is `1` for the first model request of each run.
- A source that raises an exception stops the run with `AgentRunError`.
- `AgentDefinition.instructions` and `PreparedAgentDefinition.with_instructions` accept the same sources.

Build instruction text only from values that the application controls.
Do not put secret values in the text, because stored messages keep the instructions that the model received.

### Keep the prompt cache

Providers cache the start of the prompt.
A changed instruction changes the system prompt, and the provider cannot use the cache from that point.
Follow these rules:

- Put volatile text last. Put the capability with dynamic sources after stable capabilities, and put each source after the static strings of its capability.
- Prefer values that stay the same during a run, such as the date or the working directory, over values that change on each step.
- Put a source whose text can change during a run in `PerRunInstructions`, as the next section shows.
- For text that changes during a run, use a Pydantic AI passthrough capability whose instruction function returns `InstructionPart(name=..., on_change='append')`. Pydantic AI then adds the change after the cached prompt and does not rewrite it.
- Add `wrap_pydantic_ai_capability(WarnOnCacheBusts())` from `pydantic_ai_harness.warn_on_cache_busts` to get a warning when the cached prefix becomes shorter between requests.
- Read the `ovid.prompt_prefix_changed` capability events of a run. Each event names the first piece of a request that differs from the previous request. See [Prompt prefix change log](../api/extensions.md#prompt-prefix-change-log).

### Keep one text for each run

`PerRunInstructions` calls its source at the first request of a run, and gives the same text to all later requests of that run.
The next run gets a new text:

```python
from datetime import datetime

from ovid_core.capabilities import PerRunInstructions
from ovid_core.runtime.context import RunContext


def describe_time(_context: RunContext[AppDeps]) -> str:
    return f'This run started at {datetime.now().astimezone().isoformat(timespec="minutes")}.'


instructions = ('You are a coding agent.', PerRunInstructions(describe_time))
```

Use it for a fact that changes during a run, or for a source that reads files or starts a program.
The source can be synchronous or asynchronous, and it can return `None`.

One instance can serve concurrent runs of several conversations.
It keeps the texts of the `max_runs` runs that asked last, and the default is 32.
Set a higher value when more runs are active at the same time, because an active run without a kept text calls the source again.

## Add explicit Relay messaging
For complete setup, automatic delivery, delegation, custom descriptions, and alternative connections, see
[Use Relay between agents](use-relay.md).

Relay is structurally opt-in. Create one application-owned network, bind one connection to each agent identity, and attach the
capability only to agents that should receive the four Relay tools:

```python
from ovid_core.relay import (
    InMemoryRelay,
    RelayAddress,
    RelayCapability,
    RelayDisposition,
    RelayIdentity,
    RelayToolDescriptions,
    RelayMessage,
)

relay = InMemoryRelay(capacity=100)


async def deliver_to_application(message: RelayMessage) -> RelayDisposition:
    accepted = await application_inbox.offer(message)
    return RelayDisposition.ACKNOWLEDGE if accepted else RelayDisposition.DEFER


worker_connection = relay.create_connection(
    RelayIdentity(
        address=RelayAddress('worker'),
        display_name='Worker',
    ),
    delivery_handler=deliver_to_application,
)
worker_relay = RelayCapability[AppDeps](
    connection=worker_connection,
    tool_descriptions=RelayToolDescriptions(
        send='Send messages and progress updates to a known collaborator.',
        wait='Wait for a reply from a collaborator.',
    ),
)

definition = AgentDefinition[AppDeps, Answer](
    model=ModelRef(name='primary'),
    deps_type=AppDeps,
    output_type=Answer,
    capabilities=(worker_relay,),
)
```

Share that `InMemoryRelay` instance with every connection that must exchange messages.
Connections from separate instances remain isolated.
`relay_send` returns when the recipient connection accepts the message.
It does not wait for the handler.
The connection serializes automatic handler calls.

`ACKNOWLEDGE` consumes the message.
`DEFER` or an exception leaves it pending.
Calling `set_delivery_handler()` later makes pending messages eligible.
Setting it to `None` leaves future messages pending.

The capability contributes four tools:

- `relay_send`
- `relay_wait`
- `relay_pending`
- `relay_contacts`

Use the received message ID as `reply_to` when answering.
Filter `relay_wait` by `reply_to` for exact correlation.
A receipt confirms only backend acceptance.
It does not confirm that an agent read or answered a message.


Use `RelayToolDescriptions` to override model-visible tool descriptions.
Descriptions that you omit keep their core defaults.
Use `AgentDefinition.instructions` for application-wide collaboration policy.


A distributed transport can implement the same structural seam without changing factory configuration:

```python
from ovid_core.relay import RelayCapability, RelayConnection

connection: RelayConnection = application_relay.connection_for('worker')
worker_relay = RelayCapability[AppDeps](connection=connection)
```

Core owns the Relay values, protocol, capability, tools, and process-local implementation.
The application owns:

- network selection
- identity assignment
- delivery into its agent loop
- handler policy
- startup and shutdown

`AgentFactory` remains unaware of Relay.
`RelayConnection` requires no context manager or lifecycle method.

## Use a toolset for dynamic tools

A toolset can derive available tools from run dependencies and owns optional lifecycle transitions:

```python
from collections.abc import Sequence
from typing import Any

from ovid_core.runtime.context import RunContext
from ovid_core.tools.base import BaseTool, BaseToolset


class TenantToolset(BaseToolset[AppDeps]):
    id = 'tenant-tools'

    async def prepare_for_run(self, context: RunContext[AppDeps]) -> 'TenantToolset':
        await context.deps.operations.open(context.deps.tenant_id)

        return self

    async def get_tools(
        self,
        context: RunContext[AppDeps],
    ) -> Sequence[BaseTool[AppDeps, Any, Any]]:
        return await tools_for_tenant(context.deps.tenant_id)

    async def __aexit__(self, exception_type, exception, traceback) -> None:
        await close_operations()
```

The toolset interface uses fully parameterized `Any` arguments because one toolset can contain different tools.

Each tool keeps its precise argument and result models. `prepare_for_step` can return a different toolset for an agent-loop step.

Pass application toolsets through `AgentDefinition.toolsets`, or contribute them from a capability.

## Add common hooks

```python
from ovid_core.hooks import BaseToolHook, Deny, ToolCall, ToolDecision
from ovid_core.tools import ToolResult


class ToolAuditHook(BaseToolHook[AppDeps]):
    async def handle_before_tool(self, context, call: ToolCall) -> ToolDecision | None:
        if call.source == 'mcp' and call.tool_name.startswith('admin_'):
            return Deny(message='Admin tools are not available.')

        await context.run.deps.audit.started(run_id=str(context.run.run_id), tool_name=call.tool_name)
        return None

    async def handle_after_tool(self, context, call: ToolCall, result: ToolResult) -> ToolResult | None:
        await context.run.deps.audit.completed(run_id=str(context.run.run_id), tool_name=call.tool_name)
        return None
```

Hooks run for every tool of the agent: Ovid tools, MCP tools, and tools from a Pydantic AI capability passthrough.

Pass hooks directly through `AgentDefinition.hooks` when they apply to the entire agent.
Contribute them from one capability in `CapabilityContributions.hooks` when they apply only to the tools of that capability.
Contribute them in `CapabilityContributions.agent_hooks` when a capability must see every tool call of the agent, for example a plugin capability.

A hook can change a call:

- `handle_before_tool` returns `Proceed`, `Deny`, or `RequireApproval` to replace the arguments, block the call, or ask for approval.
- `handle_after_tool` returns a `ToolResult` to replace the result.
- `handle_tool_error` returns a `ToolResult` to recover from a failure.

`handle_tool_start` runs after each approval, just before the tool. It changes nothing.

A hook that raises an exception does not let the call continue.
An exception in `handle_before_tool` denies the call.

A hook can also send content to the model with `context.enqueue(text, priority='asap')`.
The content goes into the next model request.
The method returns `None` when no run receives the content.

[Tool hooks](../api/extensions.md#tool-hooks) gives all rules.

Hooks should avoid logging raw arguments or results when those values may contain user or secret content.

## Add provider-native capabilities

`ProviderCapability` configures model features that the provider runs, and the upstream local tools for web search and web fetch:

```python
from ovid_core.capabilities.integrations import (
    ProviderCapability,
    ThinkingCapabilityConfig,
    WebSearchCapabilityConfig,
)

thinking = ProviderCapability[AppDeps](
    id='reasoning',
    config=ThinkingCapabilityConfig(effort='high'),
)
web_search = ProviderCapability[AppDeps](
    id='web-search',
    config=WebSearchCapabilityConfig(
        search_context_size='medium',
        allowed_domains=('docs.python.org',),
        max_uses=5,
    ),
)
```

The adapter maps supported configurations to Pydantic AI capabilities. Availability still depends on the selected provider and model. Unsupported integration construction fails at agent build time instead of silently degrading.

Web search and web fetch have a `strategy` field:

- `native` (the default) uses only the provider-run tool.
- `local` never uses the provider-run tool. Web search uses the upstream DuckDuckGo tool. Web fetch adds no tool. It contributes the `http` and `https` schemes of the `read` tool.
- `auto` uses the provider-run tool when the model supports it. Web search uses the DuckDuckGo tool otherwise. Web fetch always contributes the `read` schemes.

The local web search needs the `ovid-core[web-search]` extra, and the web fetch schemes need the `ovid-core[web-fetch]` extra.
For the web fetch schemes, approval, and errors, see [Read resources](read-resources.md#web-pages).

Available configuration covers thinking, web search, web fetch, image generation, X search, tool search, OpenAI compaction, and Anthropic compaction. See the [extension API](../api/extensions.md#provider-capabilities) for every field.

## Load Agent Skills

```python
from pathlib import Path

from ovid_core.skills import SkillLibraryConfig, SkillsCapability

skills = SkillsCapability[AppDeps](
    id='team-skills',
    config=SkillLibraryConfig(
        directories=(Path('.agents/skills'),),
        include=('incident-response', 'release-checklist'),
    ),
)
```

Skills default to deferred loading. The model initially sees capability metadata rather than every skill's complete instructions and tools. It loads a selected capability when needed, which reduces the initial prompt and tool surface.

Set `include` or `exclude`, never both.
List `directories` from highest to lowest precedence.

The installed Agent Skills integration reads the directories at the start of each run, not during module import or agent build.
A missing directory or an unknown skill name stops the run with `AgentConstructionError`.
See the [extension API](../api/extensions.md#agent-skills) for all rules.

## Connect MCP servers from configuration

Add the server to the final `OvidConfig`:

```python
from ovid_core.config import OvidConfig
from ovid_core.mcp import MCPServerConfig

issue_tracker = MCPServerConfig.model_validate(
    {
        'id': 'issue-tracker',
        'include_tools': ['search_issues', 'get_issue'],
        'namespace': 'issues',
        'exposure': 'deferred',
        'description': 'Read issue tracker state.',
        'transport': {
            'kind': 'http',
            'url': 'https://mcp.example.test',
            'headers': {
                'plain': {'X-Client': 'ovid-app'},
                'credentials': {
                    'Authorization': {'kind': 'callback', 'callback': 'issue-tracker-token'},
                },
            },
        },
    }
)
config = OvidConfig(models=models, mcp_servers=(issue_tracker,))
```

Pass the application credential resolver when you create the factory:

```python
factory = AgentFactory(
    config=config,
    credential_resolver=credential_resolver,
)
agent = await factory.build(definition)
```

The factory constructs each configured MCP capability and adds it to the agent. It resolves credential references before capability construction.

For stdio MCP, set `kind = "stdio"` with `command`, `args`, `cwd`, and `environment`.

Use `include_tools` to keep the exposed surface narrow. Use `namespace` to prevent collisions with local tools.

Set `exposure` to `'direct'`, `'deferred'`, `'code'` or `'hidden'`. A hidden server gives the agent no tools, but `inspect_mcp_server` can still check it. A `code` server gives its tools only to `run_code` scripts. See [Run tools from code](code-mode.md).

For a hosted server that uses OAuth, set no `Authorization` header. Pass `mcp_token_stores` to `AgentFactory` and sign in once with `ovid_core.mcp.sign_in.create_mcp_sign_in_session`. A run with a server that needs sign-in starts without its tools and emits an `ovid.mcp_sign_in_required` event.

The deferred `mcp_resources` capability gives the model `list_mcp_resources`, `list_mcp_resource_templates` and `read_mcp_resource`.

Call `create_mcp_capability` directly only for session-specific or application-generated definitions.

## Defer large capabilities

Set `defer_loading=True` when a capability is useful only for some requests and has substantial instructions or tools. Deferred loading improves initial context size but adds a capability-load step when selected. Keep always-needed, small tools eager.

Provider capabilities may have their own upstream loading behavior. Skills and MCP are the common deferred cases. For an MCP server, set `exposure='deferred'`.

## Collision rules

Capability IDs, direct toolset IDs, and effective tool IDs must be unique. The compiler raises `ExtensionCollisionError` during construction or tool discovery rather than allowing order-dependent shadowing.

Choose stable namespaced IDs when independently developed components may meet in one agent:

```text
workspace.read_text
issues.search
release.check_status
```

## Test the contract, not the adapter internals

For an application tool, test:

- Argument limits and validation.
- Dependency use and the returned `ToolResult`.
- Approval behavior.
- Timeout and cancellation behavior.
- Hook results.
- Capability composition and collision behavior.

A direct tool test can construct `ToolExecutionContext` with an Ovid `RunContext`. This test does not need a provider.
Without `events`, `context.report_progress` and `context.emit` do nothing, so the test can run a tool that sends events.

Add one agent integration test when the contract depends on adapter execution or schema publication.

## Next steps

- [Embed and expose agents](embed-agents.md) in your application.
- Review [Components](../components.md) when choosing between local tools, Skills, and MCP.
- Use the [public extension API](../api/extensions.md) for exact signatures and fields.
