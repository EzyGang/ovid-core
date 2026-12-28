# Components

You can add Ovid Core components gradually.

A basic agent needs a final configuration, an agent definition, and an `AgentFactory`.

Optional components solve additional application problems. You can add them without a change to the run result format.

## Required components

A basic agent uses these components:

| Component | Function |
| --- | --- |
| `OvidConfig` | Defines models, routes, MCP servers, run defaults, and credential references |
| `AgentDefinition` | Defines types, instructions, extensions, and agent policy |
| `AgentFactory` | Builds agents from the final configuration |
| `OvidAgent` | Supplies `run` and `stream` |

Create one factory during application startup:

```python
factory = AgentFactory(config=config)
agent = await factory.build(definition)
```

The factory supplies `DefaultModelFactory`, `ModelRouter`, and `DefaultAgentCompiler`. You only provide these lower-level components for custom integration work.

## Optional components

| Component | Use it for | Do not use it when |
| --- | --- | --- |
| Typed tools | Model access to application operations | The agent only makes output |
| Toolsets | Dynamic tools or tool lifecycle | Static tools are sufficient |
| Hooks | Audit, or a tool policy of your own | No tool interception is necessary |
| [Permission policy](guides/control-permissions.md) | Approval modes, rules, restricted folders and stored answers | The agent has no tool that changes or reaches anything |
| Provider capabilities | Reasoning, search, image generation, or compaction | Plain model requests are sufficient |
| Agent Skills | Instructions and tools from skill directories | Instructions stay in code |
| MCP | Tools or instructions from an MCP server | All extensions are local |
| [Relay](guides/use-relay.md) | Direct asynchronous messaging between application-owned agent connections | Agents never communicate directly |
| [Todo](guides/use-todos.md) | Persisted phased work shared by agents and applications | Work never needs structured progress state |
| Credential references | MCP environment variables and headers | No configured extension needs a referenced secret |
| `UsageTracker` | One budget for multiple related runs | Each result needs only local usage |
| Conversation storage | History after a request or process ends | The caller keeps history in memory |
| Codex subscription | Explicit ChatGPT subscription authentication | The application uses normal provider authentication |
| HTTP and SSE | Agent access across an HTTP interface | The application calls the agent directly |
| Stdio server | Agent access across a child-process interface | Direct calls or HTTP are better |
| AG-UI | An AG-UI user interface | The application does not use AG-UI |
| Observability | Pydantic AI OpenTelemetry spans | The application does not configure telemetry |

## Installation options

Install the base package:

```bash
uv add ovid-core
```

The base package includes these functions:

- Agent construction.
- Provider model support through Pydantic AI.
- Tools and capabilities.
- Agent Skills and MCP.
- Opt-in Relay messaging contracts, tools, and an in-memory implementation.
- Opt-in Todo state, capability, and process-local store.
- Storage interfaces.
- Codex authentication.
- Pydantic AI adapters.

Install the optional HTTP and SSE server:

```bash
uv add 'ovid-core[server]'
```

This option adds Starlette and Uvicorn.

Install the optional AG-UI server:

```bash
uv add 'ovid-core[server-ag-ui]'
```

This option also installs the HTTP server dependencies.

Install the optional local web search or local web fetch:

```bash
uv add 'ovid-core[web-search]'
uv add 'ovid-core[web-fetch]'
```

The `web-search` option adds the DuckDuckGo client. The `web-fetch` option adds the HTML-to-Markdown converter.

Some providers need an additional provider SDK. Add the applicable Pydantic AI provider option to your application.

## Model factory options

### Default provider authentication

`AgentFactory` uses `DefaultModelFactory`. By default, provider SDKs read environment variables, cloud credential chains, ADC, or provider profiles.

An application can provide API keys without environment changes:

```python
from pydantic import SecretStr


async def provider_api_key(model_id: str, provider: str) -> SecretStr | None:
    value = await application_secrets.load(model_id, provider)

    return None if value is None else SecretStr(value)


factory = AgentFactory(
    config=config,
    provider_api_key=provider_api_key,
)
```

The callback receives the configured model ID and provider name. Return `None` to use the provider default authentication.

The key remains outside `OvidConfig`. The default factory passes it directly to the provider constructor.

### Codex subscription authentication

Use `CodexSubscriptionModelFactory` only for explicit ChatGPT Codex subscription access:

```python
async with CodexAuth.create_persistent() as auth:
    model_factory = CodexSubscriptionModelFactory(
        auth=auth,
        fallback=DefaultModelFactory(),
    )
    factory = AgentFactory(config=config, model_factory=model_factory)
    agent = await factory.build(definition)
    result = await agent.run('Complete the task')
```

Keep `CodexAuth` open while the model can make requests. The fallback factory constructs models for other providers.

The Codex integration uses an undocumented backend and stateless Responses API operation. It does not change a subscription request to API-key billing.

### Custom model factories

Implement `ModelFactory` when your application has different model construction requirements.

Pass it through `AgentFactory(config=config, model_factory=...)`.

The selected compiler must support the runtime in the returned `ModelHandle`.

## Extension options

Select the smallest extension type that satisfies the requirement:

1. Use `BaseTool` for one static operation.
2. Use one capability for multiple static operations.
3. Use `RelayCapability` for agent-to-agent messaging through an application-owned connection.
4. Use `BaseToolset` for dynamic tools or lifecycle.
5. Use `BaseToolHook` for common tool behavior.
6. Use `ProviderCapability` for provider model features.
7. Use `SkillsCapability` for Agent Skills directories.
8. Define MCP servers in `OvidConfig.mcp_servers`.

`AgentFactory` constructs configured MCP capabilities. Direct capabilities remain useful for session-specific or application-generated extensions.

## Conversation options

### Caller-owned history

Pass `RunResult.history` to the next run when it is non-empty. Otherwise, append `RunResult.messages` to caller-owned history.

This preserves history replacements produced by provider compaction or history processing.

### Application storage

Implement `ConversationStore` when history must continue after the caller ends.

Use `MessageCodec` for stored messages. Your application selects the database, transaction rules, and retention policy.

### Server storage

Give a store to an Ovid server factory.

The server loads history before a run. It commits the effective history when the store supports `ConversationHistoryStore`.

## Transport options

| Application type | Recommended interface |
| --- | --- |
| Python service or worker | Direct `OvidAgent` calls |
| Desktop child process | Stdio server |
| General service integration | HTTP and SSE server |
| AG-UI user interface | AG-UI server |
| Existing web framework | Direct calls or a low-level adapter factory |

All transports use the same registered agent. A transport does not change the model, extensions, policy, or output type.

## Policy options

The default policy permits 50 requests. It also uses a 30-second tool timeout.

The default policy has no run timeout and no concurrency limit.

Each tool has two retries. The model can correct an invalid output one time.

Change only the values that your application requires.

Use `UsageTracker` when one budget applies to multiple runs. Use a child tracker for each subagent.

## Recommended adoption sequence

Use this sequence:

1. Configure one model.
2. Make one typed agent definition.
3. Add typed dependencies and structured output.
4. Add only the tools that the agent needs.
5. Add Relay only when agents need direct asynchronous communication.
6. Add a fallback route when you have a fallback requirement.
7. Add storage when conversations continue across calls.
8. Add a transport when another process needs access.
9. Add common usage tracking when runs share a budget.
10. Install a tracer provider before you build agents when you need traces.

This sequence keeps the first configuration small. It also gives you a clear path to a larger application.
