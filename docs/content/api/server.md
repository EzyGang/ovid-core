# Servers and transports

Install `ovid-core[server]` for native HTTP/SSE and stdio server support. Install `ovid-core[server-ag-ui]` for AG-UI.

## Shared server models

Import from `ovid_core.server.models`.

### `ServerConfig`

| Field | Default | Constraint |
| --- | --- | --- |
| `host` | `127.0.0.1` | non-empty |
| `port` | `8000` | 1–65535 |
| `max_body_bytes` | `1048576` | positive |
| `request_timeout_seconds` | `60.0` | positive or `None` |
| `run_timeout_seconds` | `None` | positive or `None` |
| `max_concurrency` | `32` | positive |
| `allowed_origins` | `()` | exact CORS origins |
| `shutdown_grace_seconds` | `10` | positive |
| `resume_restart_limit` | `3` | positive |
| `session_hook_timeout_seconds` | `10.0` | positive |

`request_timeout_seconds` limits each of these steps:

- The read of an HTTP request body.
- The authorization of a request, which includes the authorization of a run.
- A stdio command, except a command with `request_timeout=False`.

With `None`, the server sets no deadline for them.

`request_timeout_seconds` does not limit a run.
A run ends at the smaller of `run_timeout_seconds` and the `timeout_seconds` of the agent policy.
When one of the two values is `None`, the run uses the other value.
When both values are `None`, which is the default, the run has no deadline. The client can still cancel the run.
Set one of them when a client can leave a run without supervision, because each run holds a slot of `max_concurrency`.

`AgentRunRequest` contains these fields:

- `prompt`: a non-empty string, a non-empty array of content items, or `null`.
- `answers`: a non-empty object that maps a pending tool call ID to an answer, or `null`.
- `conversation_id`: optional.
- `resume`: `true` to continue an interrupted run. The default is `false`.
- `continue_pending`: `true` to send the pending reports of the conversation as the only new input. The default is `false`.
- `client_request_id`: an optional key from 1 to 128 characters. A client sends the same key again when it retries the same request. [Client request IDs](#client-request-ids) describes the check.

A request needs a `prompt`, `answers`, or both, unless it sets `resume` or `continue_pending`.
A request with `resume` or `continue_pending` cannot contain other run input.
A request with `answers`, `resume`, or `continue_pending` needs a `conversation_id`.
A `continue_pending` request on a conversation without pending reports gets `nothing_pending`, and no run starts.
[Report sources](#report-sources) describes the reports that use `continue_pending`.
[Deferred tool calls](#deferred-tool-calls) describes the answers.
[Resume](#resume) describes `resume`.
[User content items](runtime.md#user-content-items) lists each item and its JSON fields.

```json
{
  "prompt": [
    {"kind": "text", "content": "Describe this image."},
    {"kind": "image_url", "url": "https://example.com/chart.png"},
    {"kind": "binary", "data": "iVBORw0KGgo=", "media_type": "image/png"}
  ]
}
```

Validation rejects these prompts:

- An item with a `kind` that the content items do not include, such as a cache point.
- A URL item with `force_download='allow-local'`, because a client must not make the server read a private address.
- A `binary` item whose `data` is not Base64 text.

`max_body_bytes` is the only size limit for a prompt.
Base64 text is approximately 4/3 the size of its bytes, so increase `max_body_bytes` for large inline files.

`AgentRunResponse` contains JSON-compatible `output`, normalized `messages`, `usage`, `run_id`, and `conversation_id`. `RunResultSSEEvent` adds `kind='run_result'`.

A paused run also sets `requests`, a `DeferredToolRequests` object, and `output` is `null`.
A completed run has no `requests` key.
Thus a client that never pauses a run receives the same completed result as before.

`HealthResponse.status` is `ok` or `not_ready`.

`ServerErrorResponse` has non-empty `code` and `message`. `ServerErrorSSEEvent` adds `kind='server_error'`.
The errors `conversation_busy` and `duplicate_request` also have `run_id`. Other errors do not have this key.

A `ProviderError` uses the code `provider_error` and the HTTP status 502.
Its response also has a `provider` object, a `ProviderErrorDetails` value with these fields:

- `failure_kind`: the `ProviderFailureKind` value.
- `status_code`: the provider HTTP status, or `null`.
- `provider_code`: the error code that the provider sent, or `null`.
- `retry_after_seconds`: the wait that the provider asked for, or `null`.

Other error responses have no `provider` key.

### Deferred tool calls

A paused run ends with `tool_deferred` events, the final `usage_update`, `run_deferred`, and a result with `requests`.
To continue, send a request with the same `conversation_id` and one answer for each call in `requests`:

```json
{
  "conversation_id": "7d2c9b0e-4f5a-4bd8-9a39-3b6f0c1e2d4a",
  "answers": {
    "call-1": {"kind": "approved"},
    "call-2": {"kind": "denied", "message": "Do not delete that file."},
    "call-3": {"kind": "returned", "value": {"rows": 4}},
    "call-4": {"kind": "failed", "message": "The job did not finish."}
  }
}
```

Use `approved` or `denied` for an `approval` call.
Use `returned` or `failed` for an `external` or `question` call.
An answer cannot change the call arguments or supply approval metadata.

The server applies these authority rules before any model call:

- The store must implement `DeferredToolRequestStore`. Otherwise the server returns `deferred_tools_unavailable`.
- The server builds the resume input from the stored record. It does not use call kinds or metadata from the client.
- A call is answerable only when it is in the record and has no result in the stored messages.
- Each pending call needs exactly one answer of the matching kind.

A request that breaks the last two rules, or a request for a conversation without a record, returns `invalid_tool_answers`.
A new `prompt` without `answers` closes the pending calls as `interrupted`, and the completed run clears the record.
[DeferredToolRequestStore](persistence.md#deferredtoolrequeststore) describes the write order.

An agent with a [`DeferredToolAnswerCapability`](extensions.md#inline-deferred-answers) answers some calls during the run.
The server does not apply these rules to those answers, because the application supplies them in process.
The stored messages contain the results of the answered calls.
The `requests` of the result and the stored record contain only the calls that stay pending.
The client answers only these calls when it continues the run.

The server admits one active run for each conversation.
A second run on a conversation with an active run returns `conversation_busy` with the `run_id` of the active run.
While a partial commit keeps the conversation admitted, `run_id` is the run of that commit.
This rule applies to a new prompt and to a resume.
Runs on different conversations run at the same time.

### Persistence on failure

The native HTTP, stdio, and AG-UI servers commit the partial transcript of a run that does not complete.
This applies to these terminal paths:

- A provider, tool, or run error.
- A usage limit or a full context window.
- A timeout.
- A cancellation request.
- A client disconnect, or stdin EOF for the stdio server.

The server commits [`PartialRunResult`](runtime.md#partialrunresult) with the same store call as a completed run, then it sends the failure.
The commit does not save or clear the record of pending deferred tool calls.
The native HTTP and stdio servers keep the conversation admitted until the commit ends, even when the run already ended.
Thus a following run on the same conversation gets `conversation_busy` or loads the committed transcript.

The commit has these limits:

- A cancellation that arrives during the commit does not stop it.
- The server waits at most `shutdown_grace_seconds` for the commit before it sends the failure.
- The server never cancels the commit. A commit that is still running after the wait keeps the conversation admitted until it ends.
- A commit error never replaces the run error.

`run_failed` carries `persisted=true` when the commit finished before the server sent the event.
It carries `persisted=false` when the commit failed or did not finish in time, when there is no store, or when the run added no message.
On the next run, Pydantic AI closes each tool call of the partial that has no result, and the model sees the boundary text.

The stored outcome agrees with the error that the server sends for each stop that the server starts:

| Stop | Error code | Boundary text |
| --- | --- | --- |
| `run_timeout_seconds` or agent policy `timeout_seconds` | `timeout` | `[Run ended: timeout: Request timed out]` |
| Shutdown or stdin EOF | `run_cancelled` | `[Run ended: cancelled: Run cancelled]` |
| Client cancellation request | `run_cancelled` | `[Run ended: cancelled: Run cancelled]` |
| HTTP client disconnect | `run_cancelled`, not delivered | `[Run ended: cancelled: Run cancelled]` |

For a timeout, the partial also has `error_type='TimeoutError'`, the same value as the `run_failed` event.

### Journaled runs

When the store implements [`ConversationJournalStore`](persistence.md#conversationjournalstore), the native HTTP and stdio servers journal each admitted run.
The server creates a `RunJournal` for the conversation and passes it to `OvidAgent.stream(..., journal=...)`.
The run then commits each step and records each tool intent before the tool runs.
At the end of the run, the server writes only the messages that the step commits do not hold, then `RunEndedEntry`.
For a partial transcript, `RunEndedEntry.outcome` is the outcome of the partial, for example `cancelled` or `timeout`.
A partial commit that fails leaves the run open, so the next load recovers it.
AG-UI runs are not admitted, so the server does not journal them.

### Recovery on load

A process can stop without a commit, for example after a kill, an out-of-memory error, or a power loss.
The native HTTP and stdio servers recover the conversation when they load it for an admitted run:

1. The server admits the run, then it calls `load_journal`.
2. When the journal has an open run, the server reads the pending deferred calls, if the store implements `DeferredToolRequestStore`.
3. The server appends the entries of [`close_orphaned_tool_calls`](persistence.md#recovery) in one `append_entries` call.
4. The server loads the history again and starts the run with it.

Recovery runs before the server closes pending calls for a new prompt.
Thus the model sees the recovery text, not the generic interrupted text.
A run that a server closed with a partial commit has a `RunEndedEntry`, so recovery does not change it.
Pydantic AI closes the tool calls of that partial on the next run, as for a store without the journal.
A second load finds no open run and adds nothing.
A run that is not admitted, such as an AG-UI run, does not recover, because an open run can belong to an active run.

Recovery does not answer a pending deferred call.
A resume of that call works after recovery.

### Resume

A run that stopped without a result can continue without a new prompt.
Send a request with `resume` and the same `conversation_id`:

```json
{"conversation_id": "7d2c9b0e-4f5a-4bd8-9a39-3b6f0c1e2d4a", "resume": true}
```

The server refuses the resume before recovery changes the conversation in these conditions:

| Condition | Error code |
| --- | --- |
| The store holds pending deferred calls that have no result in the stored messages. These calls need answers. | `nothing_to_resume` |
| The journal shows `resume_restart_limit` or more stopped runs in a row. | `resume_limit_exceeded` |

[`count_restarts`](persistence.md#restart-count) gives the number of stopped runs in a row.
The `resume_limit_exceeded` message is `Run was interrupted <count> times. Send a new prompt.`
A new prompt does not have this limit, and a completed run starts a new count.
A store without `ConversationJournalStore` has no run outcomes, so the server does not apply the limit.

Then the server recovers the conversation with `replay_safe=True`, as [Recovery](persistence.md#recovery) describes.
Recovery keeps open each started call of the last response whose journal intent is safe to replay.
The server starts the run with `InterruptedRunResume`, and [Interrupted runs](agents.md#interrupted-runs) describes the run.
The run checks the effect of the current tool again before a call runs.
Thus a call runs again only when its journal intent and its current tool both have `replay='safe'`.

A conversation without an interrupted run returns `nothing_to_resume`.
For example, an empty conversation or a conversation whose last run completed has no interrupted run.
A resume that stops again gets its own partial commit and journal outcome.

### Client request IDs

A client can retry a request after it lost the response.
Send the same `client_request_id` with the retry, so that the server does not run the request again.
The server reads the key only when the store implements [`ConversationJournalStore`](persistence.md#conversationjournalstore).
A store without the journal cannot find the key, so the server ignores it.

The server stores the key in the `RunStartedEntry` of the run.
After it admits a run, the server looks for the key in the runs of the same conversation.
This check comes before the resume checks and before recovery, so nothing is written for a duplicate request.

| Earlier run with the same key | Response |
| --- | --- |
| Completed or deferred | `duplicate_request` with the `run_id` of that run. The model is not called. |
| Lost, or stopped with a partial commit | `duplicate_request` with the `run_id` of that run. The message tells the client to send a `resume` request. |
| Active | `conversation_busy` with the `run_id` of the active run. |

A key in a different conversation does not count.
A run that wrote no journal entry did not store its key.

### Steering

A client can send user content to a run with a steer request.
The native HTTP server and the stdio server accept these models from `ovid_core.server.models`:

| Model | Fields |
| --- | --- |
| `RunSteerRequest` | `content`: a non-empty `str` or a non-empty `UserContent` tuple, `mode: Literal['steer', 'follow_up']` |
| `RunSteerResponse` | non-empty `enqueue_id`, `queued: bool` |

The content has the same rules as the `AgentRunRequest` prompt.
A URL item with `force_download='allow-local'` makes the request invalid.

For an active run, the server calls `AgentStream.steer` or `AgentStream.follow_up` and returns `queued=False`.
The run stream then emits a `messages_enqueued` event with the same `enqueue_id`.

For a run that ended, the server keeps the content for the next run of the conversation and returns `queued=True`:

- The server remembers the last 1024 runs that ended.
- Each conversation keeps at most 32 pending contents. Steer contents and reports share this limit. Another steer request gets `steer_queue_full`.
- The next run of the conversation that does not set `continue_pending`, on any connection, puts all pending contents into its first model request, before the prompt, in arrival order.
- A `continue_pending` run sends only the pending reports. It removes them from the queue when it starts. The steer contents stay queued, in order, for the next run that does not set `continue_pending`.
- The journal records them in that request. `steer` and `follow_up` contents are delivered in the same way.
- The queue keeps the contents until a model request sends them. A run that fails, is cancelled, or ends before its first model request leaves them queued, in order, for the next run.
- The server keeps the pending contents only in memory. They are lost when the server process stops.

A run belongs to the stdio connection that started it, or to the agent and the authorized principal of an HTTP request.
An unknown run ID, a run that another owner started, and a run that ended before the last 1024 runs all get `run_not_active`.
One error code for these cases prevents a client from finding the run IDs of other owners.

### Conversation trees

When the store is a `ConversationTreeStore`, the native HTTP server and the stdio server list, branch, and fork conversations.
The models come from `ovid_core.server.models`:

| Model | Fields |
| --- | --- |
| `ConversationTreeArguments` | non-empty `agent_id`, `conversation_id: ConversationId` |
| `ConversationEntryRequest` | `entry_id: EntryId` |
| `ConversationEntryArguments` | the `ConversationTreeArguments` fields and `entry_id: EntryId` |
| `ConversationTreeResponse` | `conversation_id`, `leaf_id: EntryId \| None`, `origin: ForkOrigin \| None`, `entries: tuple[ConversationTreeItem, ...]` |
| `ConversationTreeItem` | `id`, `parent_id`, `kind`, `role`, `user_prompt: bool`, `preview`, `created_at`, `on_path: bool`, `workspace_change: bool \| None` |
| `ConversationBranchResponse` | `leaf_id: EntryId \| None`, `draft: str \| None`, `moved: bool`, `abandoned_workspace_tools: tuple[str, ...] \| None` |
| `ConversationForkResponse` | `conversation_id`, `leaf_id: EntryId \| None`, `pending_prompt: bool` |

Each operation authorizes the caller for the agent and the conversation, as a run does.
A fork also authorizes the caller for the new conversation before it copies the path.
A tree listing only reads the store.
A branch or a fork holds the conversation until it ends:

- During a hold, a run or another branch or fork of the conversation gets `conversation_busy` with no `run_id`.
- During an active run, a branch or a fork gets `conversation_busy` with the `run_id` of that run.
- The operation first closes the runs that a stopped process left open, as an admitted run does.
- The operation selects the leaf with `resolve_branch_target`, then calls the `handle_before_fork` hooks of the registration with a `ForkRequest`.
- A hook that cancels gives `fork_cancelled` with the hook reason, and the store does not change.

A branch moves the active leaf with `move_leaf`.
A branch to a user prompt selects the parent of the prompt and returns the prompt text as `draft`.
`draft` and the `preview` of a prompt hold no placeholder for an image or a file.
When the selected leaf is the current leaf, `moved` is `false`, and the server changes nothing.
A branch also drops the queued steering content of the conversation, because that content belongs to the old path.

A fork copies the path to the selected entry into a new conversation with `fork`, and the source does not change.
A fork at a user prompt returns `pending_prompt=true`, because the new conversation ends with an unanswered request.
A resume run with no prompt (`AgentRunRequest(resume=True)`) answers that request.

`workspace_change` and `abandoned_workspace_tools` use the tool call intents of the journal:

- A call changes the workspace when its effect `kind` is not `read`, its `replay` is `unsafe`, and it did not settle as `deferred`.
- `abandoned_workspace_tools` names these calls on the entries of the old path after the common ancestor with the new path.
- Both fields are `None` when the store has no journal.

A branch does not restore workspace files or conversation state.
An unknown entry gives `entry_not_found`.
A store that is not a `ConversationTreeStore` gives `conversation_tree_unsupported`.

## Registration and callbacks

Import from `ovid_core.server.contracts`.

### `RequestContext`

```text
RequestContext(
    *,
    method: str,
    path: str,
    headers: Iterable[tuple[str, str]] = (),
    client_host: str | None = None,
    request_id: str,
    conversation_id: ConversationId | None = None,
)
```

Read-only properties: `method`, `path`, `client_host`, `request_id`, and `conversation_id`. `get_header(name)` performs a case-insensitive lookup. `with_conversation(conversation_id)` returns a copy for that conversation. `repr` excludes headers so authorization material is not exposed.

### Authorization and dependencies

```python
class AuthorizationCallback(Protocol):
    async def __call__(
        self,
        context: RequestContext,
        resource_id: str,
        /,
    ) -> AuthorizationResult: ...

class DependenciesFactory[Deps](Protocol):
    async def __call__(
        self,
        context: RequestContext,
        authorization: AuthorizationResult,
        /,
    ) -> Deps: ...
```

Both callbacks get their arguments by position, so you can select the names of the parameters.

`AuthorizationResult(allowed, principal=None)` is immutable.

Agent transports pass the agent ID as `resource_id`. Stdio commands pass `command:<id>`.
The callback does not get the prompt of a run or the arguments of a command.

`context.conversation_id` names the conversation that the request uses, before the server loads it:

| Request | `conversation_id` |
| --- | --- |
| A run, an answer, or a resume, also over AG-UI | The conversation of the run. A new conversation already has its ID. |
| A tree or a branch | The conversation of the request |
| A fork | First the source, then in a second call the new conversation |
| A stdio command | The valid `conversation_id` of its arguments, or `None` |
| A cancellation or a steer request over HTTP | `None`, because the server compares the principal of the run |

The server does not store owners. A server with several users needs this rule in its callback:

1. Identify the user.
2. Refuse the request when the conversation has another owner.
3. Make the user the owner when the conversation has no owner and no messages. Do this in one atomic step.
4. Refuse the request when the conversation has messages but no owner, for example the conversation of a background child run.

The [document assistant](https://github.com/EzyGang/ovid-native/tree/main/examples/document_assistant) uses this rule.

`allow_parent_process` is a ready-made `AuthorizationCallback` for the stdio server of one local user:

- It allows each request on stdin with the principal `parent-process`, and checks nothing else.
- It refuses each HTTP request.
- Do not use it when the parent process forwards requests of other users, because each of them gets all rights of the server.

The server constructs dependencies only after successful authorization.

### Other callbacks

- `CommandHandler(context, authorization, arguments) -> JsonValue` handles one stdio command.
- `ReadinessCallback() -> bool` determines `/ready` state.
- `LifecycleCallback() -> None` runs at startup or shutdown.
- `ASGIApplication(scope, receive, send) -> None` is the returned native app protocol.
- `ASGIScope`, `ASGIMessage`, `ASGIReceive`, and `ASGISend` are ASGI type aliases.

### Registrations

`AgentRegistration` and `CommandRegistration` are immutable dataclasses.
`AgentRegistration.dependencies` is `None` by default, and each run then gets `None` as its dependencies.
An agent that `AgentFactory` built with a `deps_type` other than `type(None)` needs a factory. Without it, the registration raises `ValueError`.
`CommandRegistration.concurrent` is `False` by default. The [stdio server](#stdio-server) starts a command with `concurrent=True` at once.
`AgentRegistration.session_hooks` and `AgentRegistration.session_services` configure [session hooks](sessions.md#server-sessions).

IDs accept only letters, digits, `_`, and `-`. Descriptions must contain non-space characters.

The server rejects duplicate registration IDs during construction.

### Deferred registration

Import `AgentRegistry` from `ovid_core.server`.
Pass the same registry as `agents` to `create_agent_app` or `create_stdio_server`.
Both native transports resolve agents added after server construction.

Use a configured `factory` with a `primary` model, as shown in [Getting started](../getting-started.md).
Supply the application's `authorize` callback.
`AgentRegistration` associates a constructed agent with its server ID, description, and per-request dependency callback.

```python
from ovid_core.agents import AgentDefinition
from ovid_core.routing import ModelRef
from ovid_core.server import AgentRegistration, AgentRegistry, create_agent_app, create_stdio_server

registry = AgentRegistry()
app = create_agent_app(agents=registry, authorize=authorize)
stdio = create_stdio_server(agents=registry, authorize=authorize)

agent = await factory.build(
    AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        instructions=('Answer writing requests concisely.',),
    )
)
registration = AgentRegistration(id='writer', description='Answer writing requests.', agent=agent)
registry.register((registration,))
```

Register on the server event loop.
Each batch is atomic and rejects duplicate IDs, including IDs that already exist.
Registrations cannot be replaced or removed.
The registry implements `Sequence`, so existing static registration sequences remain supported.
`registry.get(agent_id)` returns the matching registration or `None` through indexed lookup.
An empty registry advertises no agents and rejects agent runs until registration.
Stdio initialization returns the current registry contents.
Authorization, agent diagnostics, concurrency limits, cancellation, and persistence apply to newly registered agents without special cases.

## Native HTTP and SSE

Import from `ovid_core.server.app`.

```python
app = create_agent_app(
    agents=registrations,
    authorize=authorize,
    config=ServerConfig(),
    store=None,
    readiness=None,
    startup=None,
    shutdown=None,
)
serve(app, config=ServerConfig())
```

`create_agent_app` returns an ASGI application. Missing server dependencies raise `ServerConstructionError`.

`serve` starts Uvicorn with the configured host, port, and shutdown timeout. This function blocks the current thread.

### Routes

| Route | Contract |
| --- | --- |
| `GET /health` | Returns `HealthResponse(status='ok')`. |
| `GET /ready` | Returns `ok`, or `not_ready` with HTTP 503 when the readiness callback returns false. |
| `POST /agents/{agent_id}/events` | Accepts `AgentRunRequest` JSON and returns an SSE stream. |
| `DELETE /agents/{agent_id}/runs/{run_id}` | Requests cancellation of an active run that belongs to the authorized principal. |
| `POST /agents/{agent_id}/runs/{run_id}/steer` | Accepts `RunSteerRequest` JSON and returns `RunSteerResponse`. [Steering](#steering) describes the contract. |
| `GET /agents/{agent_id}/conversations/{conversation_id}/tree` | Returns `ConversationTreeResponse`. |
| `POST /agents/{agent_id}/conversations/{conversation_id}/branch` | Accepts `ConversationEntryRequest` JSON and returns `ConversationBranchResponse`. |
| `POST /agents/{agent_id}/conversations/{conversation_id}/fork` | Accepts `ConversationEntryRequest` JSON and returns `ConversationForkResponse`. |

A steer request has the same principal check as a cancellation request.
`run_not_active` returns HTTP 404, and `steer_queue_full` returns HTTP 429.
[Conversation trees](#conversation-trees) describes the tree routes.
`conversation_busy` and `fork_cancelled` return HTTP 409, `entry_not_found` returns HTTP 404, and `conversation_tree_unsupported` returns HTTP 501.

Requests require `Content-Type: application/json`. Body size must not exceed `max_body_bytes`.

The server applies `request_timeout_seconds` to the body and the authorization. It enables CORS only when `allowed_origins` is not empty.

The runtime applies global and agent concurrency limits. It authorizes the agent and the conversation before history access or dependency construction.

The runtime creates a conversation ID when necessary. It loads history and appends new messages through the optional store.

The effective timeout of a run is the smaller of `run_timeout_seconds` and the agent timeout.

Native HTTP runs use an SSE stream.
Native HTTP has no synchronous run endpoint.
The SSE stream carries `AgentEvent` records and a final `run_result` with the `AgentRunResponse` fields.
The `run_started` event contains a server-generated run ID of type `RunId`.

Use the run ID with `DELETE /agents/{agent_id}/runs/{run_id}` to send a cancellation request.

A cancellation request requires a stable, non-`None` authorized principal.
The server returns a bodyless HTTP 204 response to an authorized cancellation request.
The original SSE stream delivers the terminal cancellation result asynchronously.
Unauthorized callers and callers without a principal receive HTTP 403.

The server also returns HTTP 204 for these targets without changing another run:

- A run that belongs to another authorized principal.
- A run for another agent.
- A stale run ID.
- A completed run.

The runtime emits `run_completed` or `run_deferred` only after persistence succeeds.
The runtime emits `run_result` after `run_completed` or `run_deferred`.
Cancellation or failure before durable completion produces at most one `run_failed` event before `server_error`.
The runtime sends this `run_failed` event after the partial commit ends.
The runtime does not emit `run_completed` or `run_deferred` for cancellation or failure before durable completion.
The runtime emits only `server_error` for failures before streaming starts.
A client disconnect cancels the run, and the server commits the partial transcript before it releases the conversation.

## AG-UI

Import from `ovid_core.server.ag_ui`.

```python
app = create_ag_ui_app(
    agents=registrations,
    authorize=authorize,
    config=ServerConfig(),
    store=None,
)
```

The returned ASGI app exposes `POST /agents/{agent_id}` with an AG-UI stream.

This app requires agents from `DefaultAgentCompiler`.

The server controls system prompts, tools, context, resume state, forwarded properties, run identity, and history.

The server rejects client control of these values. A client thread ID maps to an Ovid `ConversationId`.

The server rejects a user message whose content is not a string.
Use the native HTTP server or the stdio server to send a prompt with content items.

The AG-UI bridge does not support deferred tool calls.
A run that pauses for a tool call ends with a `RUN_ERROR` event.
Its message is `The AG-UI bridge does not support deferred tool calls`.
The bridge also rejects a client `resume` value.
Use the native HTTP server or the stdio server for tools that need approval, or set `AgentDefinition.tool_approval`.

The AG-UI app commits the partial transcript of a failed or cancelled run before it sends `RUN_ERROR`.
AG-UI has no `persisted` flag.
A client disconnect commits the partial only when the cancellation reaches the run while it waits for the model or a tool.
When the cancellation reaches the response while it writes an event, the stream closes without a commit.

## Stdio server

Import from `ovid_core.server.stdio`.

```python
server = create_stdio_server(
    agents=registrations,
    authorize=authorize,
    commands=(),
    config=ServerConfig(),
    store=None,
    startup=None,
    shutdown=None,
    disconnected=None,
    report_sources=(),
    events=None,
)
await server.run()
```

`StdioAgentServer.run()` reads one UTF-8 JSON request per line from stdin and writes one JSON response per line to stdout. It shares agent authorization, limits, persistence, and lifecycle behavior with the native server. An oversized line writes `request_too_large` and ends the server.

One request line, with its prompt, must not exceed `max_body_bytes`.

When the store is a `ConversationTreeStore`, the server adds three built-in commands.
The initialize response lists them after the application commands.

| Command ID | Arguments | Result |
| --- | --- | --- |
| `conversation-tree` | `ConversationTreeArguments` | `ConversationTreeResponse` |
| `conversation-branch` | `ConversationEntryArguments` | `ConversationBranchResponse` |
| `conversation-fork` | `ConversationEntryArguments` | `ConversationForkResponse` |

An application command with a built-in command ID makes `create_stdio_server` raise `ValueError`.
A built-in command reports `conversation_busy`, `entry_not_found`, `fork_cancelled`, and `conversation_tree_unsupported`, not `command_failed`.
Invalid arguments give `invalid_request`.

A failed application command reports `command_failed`.
The message is the text of the error when the command raised an `AgentRunError`, and `Command execution failed` for each other error.
These errors keep their own codes: a `CredentialError` gives `credential_error` or `authentication_error`, and a deadline gives `timeout`.

### Command helpers

Import these names from `ovid_core.server`:

| Name | Effect |
| --- | --- |
| `register_command(command_id=, description=, handler=, timeout_seconds=300, concurrent=False, request_timeout=True)` | Return a `CommandRegistration`. The handler returns a Pydantic model, and the client gets it as JSON. |
| `build_command_handler(arguments_type, operation)` | Validate the arguments, and call `operation` with them |
| `validate_command_arguments(arguments_type)` | A decorator for a handler that also needs the `RequestContext` and the `AuthorizationResult` |
| `wrap_contextless_command(callback)` | Make a handler from an async function that needs nothing of the request |
| `ConversationArguments` | A base model with `conversation_id` |
| `CancelArguments[Id]` | A `conversation_id` with either `id` or `all: true` |

```python
class RenameArguments(ConversationArguments):
    title: str


async def rename(arguments: RenameArguments) -> RenameArguments:
    await titles.save(arguments.conversation_id, arguments.title)

    return arguments


rename_command = register_command(
    command_id='rename', description='Rename a conversation', handler=build_command_handler(RenameArguments, rename)
)
```

- `timeout_seconds` and `ServerConfig.request_timeout_seconds` both limit the command. With `None`, only the limit of the server applies.
- With `request_timeout=False`, the limit of the server covers only the authorization of the command. Use it for a command that waits as long as one of its arguments says.
- Arguments that are not valid give `command_failed`.

### Command sets

Core has builders for four sets of commands. Pass their results to `commands`:

```python
server = create_stdio_server(
    agents=registrations,
    authorize=allow_parent_process,
    commands=(
        *build_authentication_commands(service),
        *build_deferred_commands(store),
        *build_task_commands(background, redactor),
        *build_mcp_commands(
            load_servers=load_servers, token_stores=token_stores, credential_resolver=EnvironmentCredentialResolver()
        ),
    ),
)
```

These commands exist only on the stdio server. The native HTTP server and the AG-UI app have no commands.
The authorization callback gets `command:<id>` and the conversation of the command, and not the other arguments.
It cannot decide about one provider or one MCP server, so use the command sets only for one local user.
[Serve a local application](../guides/serve-a-local-application.md) shows a complete server.

`build_authentication_commands(service)` takes an [`AuthenticationService`](credentials.md#sign-in-sessions):

| Command ID | Arguments | Result |
| --- | --- | --- |
| `auth-status` | None | `AuthenticationStatus` |
| `auth-start` | `provider`, `flow` | `AuthenticationSessionStarted` |
| `auth-poll` | `session_id` | `AuthenticationSessionUpdate` |
| `auth-submit` | `session_id`, `value` | `AuthenticationSessionUpdate` |
| `auth-cancel` | `session_id` | `status: AuthenticationStatus` |
| `auth-disconnect` | `provider` | `status: AuthenticationStatus` |

`build_deferred_commands(store)` takes a [`DeferredToolRequestStore`](persistence.md):

| Command ID | Arguments | Result |
| --- | --- | --- |
| `deferred-calls-list` | `conversation_id` | `requests`, with the value of `requests` in the result of the paused run, or `null` when no call waits |

A client uses it after a restart, or after a branch or a fork, to show the open calls again.
It then sends a run request with `answers`.
`load_open_requests(store, conversation_id)` gives the same calls to an application in process.

`build_task_commands(background, redactor)` takes the [`BackgroundChildRuns`](child_runs.md#service) of the application, or `None` for a server without background tasks:

| Command ID | Arguments | Result |
| --- | --- | --- |
| `tasks-list` | `conversation_id` | `tasks`, one item for each background task, with its state, its usage and its output |
| `task-cancel` | `conversation_id`, and `id` or `all: true` | `cancelled`, the number of cancelled tasks |
| `task-answer` | `conversation_id`, `id`, `approved` | `id`, `approved` |

- These commands are concurrent, so they work while a run of the conversation is active.
- The redactor removes the known secrets from the title, the prompt and the output of each task.
- A task of another conversation, and a second answer to the same calls, give `command_failed`.

`build_mcp_commands` takes these arguments:

| Argument | Use |
| --- | --- |
| `load_servers` | An async function that returns the `MCPServerConfig` values. Each command calls it again. |
| `token_stores` | A function that returns the token store of a server, as `AgentFactory(mcp_token_stores=...)` |
| `credential_resolver` | Resolves the credential references of the servers |
| `describe_sign_in` | A function that gets a server ID and returns the text for a server that needs sign-in |
| `probe_timeout_seconds` | The limit for the test of one server. The default is 15 seconds. |

| Command ID | Arguments | Result |
| --- | --- | --- |
| `mcp-list` | None | `servers`, without a connection to them |
| `mcp-status` | None | `servers`, each with its `state`, its `tools` and its `error` |
| `mcp-debug` | `server_id` | The status of one server |
| `mcp-login-start` | `server_id` | `AuthenticationSessionStarted` |
| `mcp-login-poll` | `session_id` | `AuthenticationSessionUpdate` |
| `mcp-login-submit` | `session_id`, `value` | `AuthenticationSessionUpdate` |
| `mcp-login-cancel` | `session_id` | The server |
| `mcp-logout` | `server_id` | The server |

The `state` is `connected`, `failed` or `needs_sign_in`.
The `target` of a server is its command, or its host and port. It contains no argument, path or query.
`mcp-login-start` and `mcp-logout` report `command_failed` for an unknown `server_id`, and the message names the configured servers.
`mcp-debug` returns the state `failed` with the same message.

### Server event hub

Import `ServerEventHub` and `ApplicationEvent` from `ovid_core.server`.
A `ServerEventHub` carries the events that belong to no request.
The stdio server subscribes to the hub that `events` gives, and writes each event as an `event` response with a null `request_id`.
The server also writes these events while no run is active.

```python
events = ServerEventHub()
server = create_stdio_server(agents=registrations, authorize=authorize, events=events)

events.publish(ApplicationEvent(event='build.status', payload={'text': 'passed'}))
```

| Method | Effect |
| --- | --- |
| `publish(event)` | Give a `CapabilityEvent` or an `ApplicationEvent` to each open subscription. The call does not block. |
| `subscribe()` | An async iterator of the events from the time of the call |
| `close()` | End each open subscription after it gives its queued events |

- The hub keeps no event, so `publish` drops an event that has no subscriber.
- A subscription has no size limit, so each subscriber must read its events.
- `ApplicationEvent` has `kind='application_event'`, a non-empty `event` name and a JSON `payload`. It has no `run_id`, `conversation_id` or `sequence`.
- `BackgroundChildRuns` publishes the events of [background child runs](child_runs.md#events) to the hub that it gets.
- `report_sources` gives the server the services whose reports the server delivers. It does not select the events that the server writes.
- The native HTTP server and the AG-UI app do not use the hub.

### Report sources

Import `ReportDelivery`, `ReportSink` and `ReportSource` from `ovid_core.reports`.
A report source is a service that sends text reports into a conversation, for example `BackgroundChildRuns`.

```python
class ReportSource(Protocol):
    def bind_report(self, report: ReportSink) -> None: ...
```

- `create_stdio_server(report_sources=...)` takes a sequence of sources. The default is `()`.
- The server calls `bind_report` once on each source when the server is created. The sink that it gives delivers into the run queue of the server.
- A `ReportSink` is an async callable with the arguments `conversation_id` and `content`, and the keyword argument `urgent`, `False` by default. It returns a `ReportDelivery`.
- `delivered`: an active run of the conversation got the report. The next model request of the run has an urgent report. Another report is a follow-up, so the model gets it when the run would end.
- `queued`: no run of the conversation was active, so the report waits in the pending queue. A `continue_pending` request sends it.
- `dropped`: the pending queue of the conversation was full, so the report is lost.
- [Background child runs](child_runs.md#background-child-runs) describes the reports of `BackgroundChildRuns`.

### Stdio request models

Import from `ovid_core.server.stdio_models`. Every request has `version=1` and non-empty `request_id`.

| Model | Additional fields |
| --- | --- |
| `StdioInitializeRequest` | `type='initialize'` |
| `StdioRunRequest` | `type='run'`, non-empty `agent_id`, `request: AgentRunRequest` |
| `StdioCommandRequest` | `type='command'`, non-empty `command_id`, `arguments: JsonValue=None` |
| `StdioCancelRequest` | `type='cancel'`, non-empty `target_request_id` |
| `StdioSteerRequest` | `type='steer'`, `run_id: RunId`, and the `RunSteerRequest` fields |

`StdioRequest` is the discriminated union on `type`.

### Stdio response models

Every response has `version=1` and `request_id: str | None`.

| Model | Additional fields |
| --- | --- |
| `StdioInitializedResponse` | `type='initialized'`, agent and command `StdioDescriptor` tuples |
| `StdioEventResponse` | `type='event'`, `event`: an `AgentEvent` or an `ApplicationEvent` |
| `StdioRunResultResponse` | `type='run_result'`, `result: AgentRunResponse` |
| `StdioCommandResultResponse` | `type='command_result'`, JSON `result` |
| `StdioSteerResultResponse` | `type='steer_result'`, `result: RunSteerResponse` |
| `StdioErrorResponse` | `type='error'`, `error: ServerErrorResponse` |

`StdioResponse` is their union. Initialization enumerates registrations. A run may emit multiple event responses and exactly one final result or error response. Commands return one command result or error.
An event response from the [server event hub](#server-event-hub) has a null `request_id`.

A paused run uses the same frames.
Its last event response carries `run_deferred`, and its `run_result` frame carries a result with `requests`.
A `StdioRunRequest` with `request.answers` resumes the paused run on the same `conversation_id`.
Because runs on one connection execute in FIFO order, a resume that follows a paused run starts after the server stores that run.

Runs and commands execute in FIFO order, except commands with `concurrent=True`.
A concurrent command does not wait for earlier requests, and later requests do not wait for it.
Its result or error frame can arrive between the event frames of a run.
Initialization, cancellation, and steer requests remain available while a run executes.
A steer request gets one steer result or error response at once. [Steering](#steering) describes the contract.
A cancellation request targets only a run request from the same stdio connection.
The target can be a queued run or a run before streaming starts.
The stdio server does not repeat authorization or compare principals for cancellation requests.

The stdio server does not acknowledge successful or stale cancellation requests.
The stdio server sends terminal frames for cancellation on the original run request.
An internal cancellation failure produces an error that contains the cancellation request ID instead.

The stdio server uses the same durable completion ordering as the native HTTP SSE stream.
The stdio server starts cleanup when any of these conditions occurs:

- The input reaches EOF.
- An input line exceeds the size limit.
- The server shuts down.

Cleanup follows this sequence:

1. The stdio server calls `disconnected`. An application can start a limit for its own process end there, because a blocked tool can delay the steps below.
2. The stdio server cancels active runs.
3. Each cancelled run starts its partial commit, waits for it for at most `shutdown_grace_seconds`, and writes its `run_failed` and error frames.
4. The stdio server waits for the run tasks and the active commands for at most `shutdown_grace_seconds` together.
5. The stdio server cancels each command that did not end in that time, and sends no response for it.
6. The stdio server invokes the shutdown callback, which has its own `shutdown_grace_seconds` limit.

A cancelled command can still end its cleanup, and the server waits for it without a limit.
So protect a write of several steps from the cancellation, for example with `asyncio.shield`, and wait for its end.

The wait in step 4 also bounds the commit waits of step 3, so the server adds no other wait for the commits.
A commit that does not finish in that time is not cancelled, and the process can exit before it ends.
