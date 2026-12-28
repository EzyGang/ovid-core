# Public API overview

This section is the exact interface reference.
Read [Why Ovid Core](../why-ovid-core.md) for the design motivation.
Read [Architecture](../architecture.md) for internal behavior.
Use the [guides](../getting-started.md) for task-oriented integration.

| Area | Modules | Reference |
| --- | --- | --- |
| Shared immutable Pydantic bases | `ovid_core.models` | [Models and configuration](configuration.md) |
| Configuration models, validation, loading, migrations | `ovid_core.config.models`, `.loading`, `.errors` | [Models and configuration](configuration.md) |
| Serializable credential references and resolution | `ovid_core.credentials.models`, `.resolvers` | [Credentials](credentials.md) |
| Provider authentication definitions, flows, registry, and sign-in sessions | `ovid_core.authentication` | [Credentials](credentials.md#provider-authentication-registry) |
| Model selectors, handles, factories, and routing | `ovid_core.routing.models`, `.factory`, `.router` | [Routing and agents](agents.md) |
| Agent definitions, construction, runtime, and streaming | `ovid_core.agents` | [Routing and agents](agents.md) |
| Agents for one small task, and agents that follow a configuration | `ovid_core.text_agent`, `ovid_core.rebuilding` | [Routing and agents](agents.md#agent-for-one-small-task) |
| Normalized messages, content items, identities, contexts, events, and results | `ovid_core.messages`, `ovid_core.runtime.*` | [Messages and runtime](runtime.md) |
| Usage, limits, retries, and instrumentation policy | `ovid_core.usage.*`, `ovid_core.policy`, `ovid_core.observability` | [Usage, policy, and observability](usage-policy.md) |
| Tools, toolsets, hooks, capabilities, skills, and MCP | `ovid_core.tools.*`, `ovid_core.hooks.base`, `ovid_core.capabilities.*`, `ovid_core.skills`, `ovid_core.mcp.*` | [Tools and capabilities](extensions.md) |
| Artifacts for long tool output and the `artifact://` scheme | `ovid_core.artifacts` | [Tools and capabilities](extensions.md#artifact-store) |
| Agent-to-agent Relay messaging | `ovid_core.relay` | [Tools and capabilities](extensions.md#relay) |
| Session lifecycle hooks with cancel and override results | `ovid_core.sessions` | [Session hooks](sessions.md) |
| Summarizing compaction in a run and outside a run | `ovid_core.compaction` | [Compaction](compaction.md) |
| Phased todo state, persistence, service, and capability | `ovid_core.todo.*` | [Todo state and capability](todo.md) |
| Child runs with profiles, a `task` tool, events, approvals, and durability | `ovid_core.child_runs` | [Child runs](child_runs.md) |
| Approval modes, rules, restricted folders, grants and a command blocklist | `ovid_core.permissions` | [Control permissions](../guides/control-permissions.md) |
| Conversation persistence, tool intent journal, and recovery | `ovid_core.persistence`, `ovid_core.journal`, `ovid_core.recovery` | [Persistence](persistence.md) |
| ChatGPT Codex subscription authentication and models | `ovid_core.codex.*`, `ovid_core.adapters.pydantic_ai.codex` | [Codex subscription](codex.md) |
| Native HTTP, SSE, stdio, and AG-UI servers | `ovid_core.server.*` | [Servers and transports](server.md) |
| Pydantic AI and Starlette compatibility boundaries | `ovid_core.adapters.pydantic_ai.*`, `ovid_core.adapters.starlette.*` | [Pydantic AI adapters](adapters.md) |
| Scripted model, stdio client, and store suites for tests | `ovid_core.testing` | [Test an agent](../guides/test-an-agent.md) |
| Exception hierarchy | `ovid_core.errors`, domain error modules | [Errors](errors.md) |

## API conventions

- All Ovid Pydantic DTOs inherit `ovid_core.models.BaseModel`.
- Ovid models are immutable and reject extra fields.
- Root identifier values inherit `BaseRootModel`.
- Generic runtime contracts use Python 3.14 type parameters such as `AgentDefinition[Deps, Output]`.
- Protocols describe application implementations. Structural typing is sufficient. Inheritance is optional.
- Async methods perform provider, credential, storage, tool, or transport I/O.
- Discriminated unions use the `kind` or `type` field for JSON validation.
- `JsonValue` means a JSON-compatible scalar, list, or mapping accepted by Pydantic.
- Defaults shown in this reference are part of the current public contract.

## Pydantic model operations

Each Ovid model supports the normal Pydantic operations.

These operations include `model_validate`, `model_validate_json`, `model_dump`, `model_dump_json`, and `model_copy`. Ovid models reject changes after construction.
