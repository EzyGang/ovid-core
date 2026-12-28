# Session hooks

Session hooks observe the start and the end of a conversation session, and the end of each run.
They can also cancel or change a fork or a compaction of the conversation history.
Import the hook contracts and `SessionHookRunner` from `ovid_core.sessions`.
Import `SessionHookError` from `ovid_core.errors`.

## Hook contract

Subclass `BaseSessionHook` and override the async methods that you need:

```python
async def handle_session_start(self, context) -> None: ...
async def handle_session_shutdown(self, context, reason) -> None: ...
async def handle_run_end(self, context, end) -> None: ...
async def handle_before_fork(self, context, request) -> ForkDecision | None: ...
async def handle_before_compact(self, context, request) -> CompactionDecision | None: ...
async def handle_after_compact(self, context, request) -> None: ...
async def handle_compact_failed(self, context, request, error) -> None: ...
```

Each default returns `None` and changes nothing.

`context` is a `SessionContext`, an immutable dataclass with these fields:

| Field | Value |
| --- | --- |
| `agent_id` | The ID of the agent registration. |
| `conversation_id` | The `ConversationId` of the session. |
| `messages` | The conversation history as a tuple of `AgentMessage` values. Hooks cannot change it. |
| `services` | The `AgentServices` that the application gives to the hooks. |

`reason` is a `SessionShutdownReason`. The server always gives `'server_close'`.

`end` is a `RunEnd` with the `run_id` and the `outcome` of the run.
The outcome is `'completed'`, `'failed'`, `'cancelled'`, `'deferred'`, or `'lost'`.

## Decisions

`ForkDecision` has these fields:

- `cancel`: `True` stops the fork. The default is `False`.
- `reason`: an optional text that tells the application why the hook stopped the fork.

`CompactionRequest` has these fields:

- `history`: the messages that the compaction replaces.
- `instructions`: optional instructions for the compaction. The default is `None`.

`CompactionDecision` has these fields:

- `cancel`: `True` stops the compaction. The default is `False`.
- `history`: a replacement for `CompactionRequest.history`, or `None` to keep it.
- `instructions`: a replacement for `CompactionRequest.instructions`, or `None` to keep them.

## The runner

`SessionHookRunner(hooks, timeout_seconds=...)` runs a tuple of hooks.
Each hook call has the time limit `timeout_seconds`.

The runner has these notification methods:

- `handle_session_start(context)` calls the hooks in registration order.
- `handle_session_shutdown(context, reason)` calls the hooks in reverse registration order.
- `handle_run_end(context, end)` calls the hooks in registration order. A hook can [remove its time limit](#run-ends).

A notification that raises an exception or exceeds the time limit does not stop the other hooks.
The runner logs the failure with the `ovid_core.sessions.runner` logger and continues.

### Fork

`await runner.fork(context, request, fork=...)` does these steps:

1. It calls `handle_before_fork` of each hook in registration order.
2. It stops at the first decision with `cancel=True` and returns that `ForkDecision`.
3. If no hook cancels, it calls `fork(request)` and returns its result.

`ForkRequest` has these fields:

- `entry_id`: the leaf that the operation selects, from `resolve_branch_target`. It is `None` for the empty path.
- `mode`: `'branch'` moves the leaf of the conversation. `'fork'` copies the path into a new conversation.

`context.messages` holds the path history before the operation.
[Conversation trees](persistence.md#conversation-trees) describes the target rules.

### Compaction

`await runner.compact(context, request, compact=...)` does these steps:

1. It calls `handle_before_compact` of each hook in registration order.
2. It stops at the first decision with `cancel=True` and returns that `CompactionDecision`. No other hook runs.
3. It applies the `history` and `instructions` of each other decision to the request. The next hook receives the changed request.
4. It calls `compact(request)` with the final request.
5. If `compact` succeeds, it calls `handle_after_compact` of each hook with the final request, and returns the result of `compact`.
6. If `compact` raises an exception, it calls `handle_compact_failed` of each hook, and then raises the exception again.

`handle_after_compact` and `handle_compact_failed` are notifications, so a failure in these hooks does not fail the compaction.
A cancelled compaction calls neither of them.

```python
from ovid_core.sessions import CompactionDecision, CompactionRequest, SessionContext, SessionHookRunner

runner = SessionHookRunner(registration.session_hooks, timeout_seconds=10)
context = SessionContext(
    agent_id=registration.id,
    conversation_id=conversation_id,
    messages=history,
    services=registration.session_services,
)
result = await runner.compact(
    context,
    CompactionRequest(history=history, instructions=instructions),
    compact=lambda request: compactor.compact(request.history, instructions=request.instructions),
)
if isinstance(result, CompactionDecision):
    return
```

### Hook failures

`handle_before_fork` and `handle_before_compact` fail closed.
An exception or a timeout in one of them raises `SessionHookError` and the operation does not run.
The error has these attributes:

- `hook`: the class name of the hook.
- `phase`: `'before_fork'` or `'before_compact'`.

The original exception is `__cause__`.
The runner does not catch `asyncio.CancelledError`.

## Server sessions

`AgentRegistration` has two fields for session hooks:

- `session_hooks`: a tuple of `BaseSessionHook` values. The default is `()`.
- `session_services`: the `AgentServices` that the server puts in `SessionContext.services`. The default is an empty `AgentServices()`.

`ServerConfig.session_hook_timeout_seconds` sets the time limit of each hook call. The default is `10.0`.
Only a [run end](#run-ends) can have no limit.

A session belongs to one server process.
The server starts a session the first time that the process opens a conversation for an agent registration.
Thus a deployment with many processes starts the same conversation one time in each process.

The server calls `handle_session_start` after these checks pass:

1. The authorization check and the admission of the run.
2. The [client request ID](server.md#client-request-ids) check.
3. The [resume](server.md#resume) checks.
4. The [recovery on load](server.md#recovery-on-load).

A request that one of these checks refuses starts no session.
`SessionContext.messages` is the history after the recovery.
The server gives the same context at shutdown, so `messages` does not contain the later runs.
A failure in `handle_session_start` does not fail the run.

### Run ends

The server calls `handle_run_end` one time for each run end that is in the store:

- A run that completed, failed, reached a time limit, or was cancelled. A time limit has the outcome `'failed'`.
- A run that waits for deferred answers has the outcome `'deferred'`. Its continuation is a run with its own end.
- A run that a stopped process left open has the outcome `'lost'`. The server calls the hook when it closes that run on the next load.

A run end that the store did not save calls no hook.
The conversation accepts no other run before the hooks return or reach their time limit.
A slow task must therefore run in the background.
A cancellation or a time limit of the run does not stop the hooks.

Some work must end before the user continues, for example a backup of the files that the run changed.
Set `run_end_has_time_limit = False` on the hook class for such work.
Then `handle_run_end` of this hook has no time limit, and the conversation stays busy until it returns.
Make sure that the call always ends. The other methods of the hook and the other hooks keep the limit.

```python
from ovid_core.sessions import BaseSessionHook, RunEnd, SessionContext


class RunCounter(BaseSessionHook):
    def __init__(self) -> None:
        self.failed = 0

    async def handle_run_end(self, context: SessionContext, end: RunEnd) -> None:
        self.failed += end.outcome == 'failed'
```

When the server closes, it first waits for the active runs and their partial commits.
Then it calls `handle_session_shutdown` with `'server_close'` for each started session, in start order.
The hooks of one session run in reverse registration order.

The server calls `SessionHookRunner.fork` for its built-in branch and fork operations, as [Server](server.md) describes.
The server does not compact a conversation. An application that compacts history calls `SessionHookRunner.compact` itself.

## Plugin session hooks

A plugin registers session hooks with `registrar.register_session_hooks(*hooks)`.
`PluginHost.session_hooks` contains the hooks of all enabled plugins, in plugin order and registration order.
Ovid Core does not add them to an agent automatically.
Give them to `AgentRegistration.session_hooks`:

```python
registration = AgentRegistration(
    id='writer',
    description='Write a short response.',
    agent=agent,
    dependencies=dependencies,
    session_hooks=plugins.session_hooks,
)
```
