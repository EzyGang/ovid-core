# Child runs

A child run is an Ovid agent run that a tool of a parent run starts in its own child conversation.
`ChildRunCapability` gives the parent agent one tool, `task`, that starts a child run of one profile.
The child has its own model, instructions, tools, budget and history.
The parent receives only the output text of the child and the result metadata.

The `ovid_core.child_runs` package exports the capability, the profile, the store protocol and the models.
The capability is opt-in. Core adds no child run to an agent by itself.

## Profiles

`ChildProfile[Deps]` names one kind of child run.

| Field | Meaning |
| --- | --- |
| `name` | The value of the `profile` argument of `task` |
| `description` | The text that the instruction shows to the parent model |
| `agent` | An `OvidAgent[Deps, str]` that the application builds with `AgentFactory` |
| `limits` | The `AgentUsageLimits` of each child run of this profile, 50 requests by default |
| `timeout_seconds` | The time limit of one `task` call, 1,800 seconds by default. `None` sets no limit. |

The child receives the deps of the parent run, so children and parent share the workspace.
A profile agent must not have tools that ask the user, because a child cannot wait for an answer.
The timeout of the parent run also ends its foreground children, so it must be longer than the timeout of a profile.

The policy of the profile agent also limits the child, and `AgentRunPolicy` permits 50 requests by default.
For a higher request limit or for no limit, set `AgentRunPolicy(limits=AgentUsageLimits(requests=None))` on the profile agent.
Add `RequestBudgetCapability` with the value of `limits.requests` to the profile agent, so that the last request of the child is a final report.

## Capability

`ChildRunCapability[Deps]` has these fields:

| Field | Meaning |
| --- | --- |
| `profiles` | The child profiles. Give at least one profile. |
| `store_for` | A function that returns the `ChildRunStore` of the children of one parent conversation. `None` (the default) uses the store of `background`. |
| `max_running` | The maximum number of running children of this capability, 4 by default |
| `max_depth` | The maximum depth of the child tree, 1 by default |
| `background` | A `BackgroundChildRuns` service, or `None` (the default) for no background children |

A `ChildRunStore` is a `ConversationJournalStore` that is also a `DeferredToolRequestStore`.
A capability without `store_for` and without `background` raises `ValueError`.

The capability adds a static instruction that lists the profiles with their descriptions, so the list stays in the cached prompt prefix.
A parallel `task` call waits for a free slot when `max_running` children run.
Each child has the depth of its parent plus one, and an agent at `max_depth` does not get the `task` tool.
The default depth of 1 lets only the top-level run start children.

## The task tool

The `task` arguments are `profile`, `title`, `prompt` and an optional `resume`.

- `title` is a short text for the user. The child does not get it. It is `None` when the model gives no title.
- An unknown profile asks the model to try again with the valid names.
- `resume` is the child conversation ID of an earlier `task` call. The tool refuses an ID that the store does not hold.
- The tool effect is `external` with `unsafe` replay, because a child can change files. A resume never runs a lost `task` call again.
- The tool timeout is the largest profile timeout plus a grace time of 10 seconds. The tool has no timeout when a profile has none. The default tool timeout of the agent policy does not stop a child.

The child conversation ID is `uuid5(parent_conversation_id, tool_call_id)`.
A new run of the same parent call, for example after an approval, finds the same child.

## Result

`ChildRunResult` has the output text of the child as `content`.
Its `metadata` is a dumped `ChildRunMetadata` with these fields:

- `child_conversation_id`
- `child_run_id`
- `profile`
- `title`
- `outcome`
- `usage`, the usage of the child
- `duration_ms`
- `background`, `true` for a background start and for the result of a background child

The parent history keeps this metadata, so the parent model can pass `child_conversation_id` as `resume`.

## Outcomes

The outcomes are the run end values of the journal (`RunEndOutcome`), so a child result and a child journal use the same words.

| Outcome | Cause | `content` |
| --- | --- | --- |
| `completed` | The child ended with an output | The child output |
| `timeout` | The child did not end within `timeout_seconds`, or its run timeout ended it | The last child text |
| `usage_limit` | The child reached its `limits` | The limit message, and then the last child text |
| `context_overflow` | The child history did not fit in the context window of the model | The error message |
| `failed` | The child raised another error | The message of an Ovid error, or `Agent run failed` with the class name of the exception |

A background child also has the outcomes `started` and `cancelled`. See [Background child runs](#background-child-runs).

One failed child does not end the parent run.
When the parent run is cancelled, the cancellation reaches the child run, and the child journal ends with `cancelled`.
A timeout cancels only the child.

## Events

The tool sends child events into the parent stream as `CapabilityEvent` values with the parent tool call ID.
Each payload is JSON. A client checks the `event` name, because the event union does not type the payloads.

| Event | Payload |
| --- | --- |
| `child_run.started` | `ChildRunStarted`: `child_conversation_id`, `child_run_id`, `profile`, `title`, `depth`, the first 4,096 characters of the prompt and `background` |
| `child_run.event` | One child `ToolCallEvent`, `ToolResultEvent`, `ToolDeferredEvent`, `UsageUpdateEvent` or `ProviderRetryEvent` |
| `child_run.finished` | `ChildRunFinished`: `outcome`, `usage`, `duration_ms` and the first 4,096 characters of the output |

Text and thinking deltas of the child stay out of the parent stream.
The `usage` of a `UsageUpdateEvent` is the total of one child run, and it replaces the earlier value of that run.
The `usage` of `child_run.finished` is the total of all child runs of the `task` call, so a client must not add it to the event values.
A `task` call that defers the parent sends no `child_run.finished` event.

## Approvals

This path runs only when a child tool asks for approval.
A profile agent without approvals runs every call without a parent deferral.

1. The child run ends deferred, and the store keeps its pending calls.
2. The tool raises `ToolApprovalRequired`. Its metadata holds `child_run`, a dumped `ChildApproval`.
3. The parent run ends deferred with one approval for the `task` call.
4. When the application approves the call, the tool resumes the same child with every pending approval approved. It asks again when the child now waits for calls that the approval did not show.
5. When the application denies the call, the child keeps its pending calls.

`ChildApproval` holds the child conversation ID, a one-line `summary` and one `ChildPendingCall` for each pending call.
A `ChildPendingCall` holds the tool name, the arguments, the approval reason and the `metadata` of the `DeferredToolRequest`.
The `metadata` is `None` when the request of the child has none.

A later `task` call with `resume` answers the pending approvals of the child as denied.
The denial message is `The parent run continued with a new prompt.`
A child pending call of kind `external` or `question` gets a failed answer with the message `A child run cannot wait for this call.`

## Durability

The child runs through `RunCoordinator.stream` with `store_for(parent_conversation_id)` as its store.
Its steps, tool intents and tool results are durable before the next step, as in a top-level run.

- The parent journal records the `task` intent with its `external` kind and its `unsafe` replay.
- After a process loss, the next load of the parent closes the open `task` call as interrupted.
- A resume of the parent does not run that call again.
- The next `task` call for the same child conversation first closes the lost child run and its open tool calls.

## Background child runs

A background child is a child run that a `task` call starts and that keeps running after that call returns.
The parent model can do other work while the child runs.
A report tells the parent model when the child ends, so the parent model does not poll.

### Service

`BackgroundChildRuns` owns the background children of an application and their records.
It publishes its events to the `ServerEventHub` that the application gives as `events`.
The application creates one instance for its lifetime and gives it to `ChildRunCapability(background=...)`.
A new agent build with the same service keeps the running children.
These children still use the agents and the resources of the old build.
Close the resources of the old build only after `wait_for_profiles` ends for its profiles:

```python
await background.wait_for_profiles(old_capability.profiles)
await old_workspace.close()
```

The next example creates the service and gives it to the server.
The children use `history_store` when it is a `ChildRunStore`.
Give `store_for` only when the children need another store. It returns the store of the children of one parent conversation:

```python
events = ServerEventHub()
background = BackgroundChildRuns(
    history_store=store,
    events=events,
    max_background=4,
    background_limits=AgentUsageLimits(requests=200),
    shutdown_grace_seconds=3,
)
server = create_stdio_server(
    agents=agents, authorize=authorize, store=store, report_sources=(background,), events=events
)
```

| Method | Effect |
| --- | --- |
| `list_records(parent_conversation_id)` | The `BackgroundChildRecord` values of the conversation, in start order |
| `collect(parent_conversation_id, child_conversation_id, wait_seconds=0)` | The `ChildRunResult` of an ended child, or `None` when the child does not end within `wait_seconds` |
| `cancel(parent_conversation_id, child_conversation_id)` | Cancel a running or waiting child, wait for its partial commit, and return whether a child was cancelled |
| `cancel_all(parent_conversation_id)` | Cancel every running or waiting child of the conversation, and return the count |
| `cancel_for_profiles(profiles, reason=...)` | Cancel every running or waiting child of these `ChildProfile` objects in all conversations, and return the count. The report and the event of each child contain `reason`. |
| `wait_for_profiles(profiles)` | Wait until every child of these `ChildProfile` objects ended, also a child that waits for an approval. A cancellation of the wait does not cancel a child. |
| `answer(parent_conversation_id, child_conversation_id, approved=...)` | Answer the whole batch of pending calls of a waiting child |
| `aclose()` | Refuse new starts, cancel every child, and wait up to `shutdown_grace_seconds` for the partial commits. The hub stays open. The end of an `async with` block over the service calls it too. |

`answer`, `cancel` and `collect` raise `BackgroundChildError` for a child of another conversation.
`answer` and `collect` also raise it for an unknown child, and `cancel` returns `False`.
`answer` also raises it for a child that does not wait for an answer in this process, for example after a first answer.
[`build_task_commands`](server.md#command-sets) gives a stdio client the list, the cancel and the answer.
`cancel_for_profiles` and `wait_for_profiles` compare the identity of the profiles, because two agent builds can have equal profiles.

The `AgentDefinition.redactor` of the parent agent also applies to the events, the reports, the records, and the results of its children.
The text that one model sends to another model does not change, and only its event is redacted.

### Tools

With a service, `task` gets the argument `background`, and the capability adds four tools.
These tools exist only in the top-level run.

| Tool | Effect | Arguments | Result |
| --- | --- | --- | --- |
| `task` with `background: true` | `external`, `unsafe` replay | `profile`, `title`, `prompt`, `resume` | `Started background task <id> (<profile>).` at once |
| `task_status` | `read`, `safe` replay | `ids`, optional | One line for each child: the ID, the profile, the state, the elapsed time, the tokens, the tool call count and the last tool |
| `task_collect` | `read`, `safe` replay | `id`, `wait_seconds` from 0 to 300 | The full output and the `ChildRunMetadata` of an ended child, or the status line |
| `task_cancel` | `external`, `safe` replay | `id` | The cancel confirmation, or the status line of a child that does not run |
| `relay_send` | `external`, `unsafe` replay | `to`, `message`, optional `reply_to` | The receipt with the message ID. See [Messages](#messages). |

- An ID that is not a background child of the parent conversation asks the model to try again with the valid IDs.
- The `task_collect` timeout is 310 seconds, because a tool has one fixed timeout.
- A `task` call with `resume` for a running or waiting background child gets a tool failure.
- The start metadata has `outcome: "started"`, `background: true`, zero usage and a duration of 0.
- The capability adds one static instruction. It tells the model that the tasks of one response report together, when to start tasks in one response, and when to use `relay_send`.
- A `run_code` script cannot call these tools.

### Messages

A parent and its background children can exchange messages while they work.
The service keeps one in-memory [Relay](extensions.md#relay) network for each parent conversation, so a parent cannot reach the children of another conversation.
The address of a child is its child conversation ID. The address of the parent is `main`.

The parent always has `relay_send`. Add `ChildMessagesCapability` to the capabilities of a profile agent to give the child its tools:

```python
from ovid_core.child_runs import ChildMessagesCapability

definition = AgentDefinition[AppDeps, str](
    model=ModelRef(name='worker'),
    deps_type=AppDeps,
    output_type=str,
    capabilities=(ChildMessagesCapability[AppDeps](background=background),),
)
```

Only a child that runs in the background gets these tools.
A foreground child does not get them, because its parent waits in the `task` call and cannot answer.

| Child tool | Effect | Arguments | Result |
| --- | --- | --- | --- |
| `relay_send` | `external`, `unsafe` replay | `to`, `message`, optional `reply_to` | The receipt with the message ID. The only address is `main`. |
| `relay_wait` | `external`, `unsafe` replay | `timeout_seconds` from 0 to 600, 600 by default | The next message from the parent |

A message from the parent to a child has this path:

- A `relay_wait` call that waits gets the message first.
- Otherwise, the next model request of the child gets the message.
- A child that waits for a slot or for an approval gets the message when it continues.
- When the child ends before a model request takes a message, the report of the child gives the number of these messages.
- A message to a child that does not run is a tool failure. The failure tells the model to continue the child with `task` and `resume`.

A message from a child to the parent goes through the report sink:

- An active run of the parent conversation gets the message in its next model request.
- Otherwise, the message goes into the pending queue as a report, and the service emits `child_run.report_queued` after the sibling wait.
- When the queue is full or the service has no report sink, the child gets a tool failure.

The text of a message gives the sender, the message ID, the content, and the `relay_send` arguments for an answer.

When `relay_wait` gets no message in time, the result tells the child to continue and to state its assumption in the report.
A child that waits in `relay_wait` keeps its `max_running` slot, and its profile timeout continues.
Messages are in memory only, so a process loss also loses the messages that a child did not receive.

The service publishes one [`child_run.message`](#events) event for each accepted message, in both directions, so an application can show the conversation.
A message that ends in a tool failure or in a request to try again has no event.
An event tells that the message was accepted, and not that a model read it.

### States

A state is `running` or a journal run end value.

| State | Meaning |
| --- | --- |
| `running` | The child runs, or it waits for a free `max_running` slot |
| `deferred` | The child waits for an answer to its pending calls |
| `completed`, `failed`, `timeout`, `usage_limit`, `context_overflow` | The outcomes of a child run, as for a foreground child |
| `cancelled` | `task_cancel`, `cancel`, `cancel_all` or `aclose` cancelled the child |
| `lost` | The journal of the child has no ended last run, and no task of this process runs the child |

After a restart, the state of a child is the outcome of the last run in its journal, or `lost` when that run did not end.

### Reports

The service sends each report with `report(parent_conversation_id, text)`. Each ended child is in one report.
The text of a child holds the ID, the profile, the outcome, the duration, the tokens and the first 4,096 characters of the output.
When the output is longer, the text tells the model to call `task_collect` for the rest.

A cancelled child has the short text `Background task <id> (<profile>) was cancelled.`, so the parent model knows that the child does not run.
After `cancel_for_profiles`, the given reason follows this sentence.
When a child did not receive all messages of the parent, its text also has `Messages from you that the task did not receive: <count>.`
`aclose()` sends no reports.

A group is the set of background children that the parallel `task` calls of one parent model response start.
The service identifies a group by the parent run ID and the run step of these `task` calls.

- While a child of the group is `running`, the service holds the reports of the ended children of the group.
- A child in the state `deferred` does not hold the reports, because it waits for the user and not for work.
- When no child of the group is `running`, the service sends one joined report for all held children.
- The first line of a joined report is `<N> background tasks started together have ended.`
- Then the joined report has the text of each child, in start order, with the 4,096-character preview and the `task_collect` hint of that child.
- A report for one child has only the text of that child. This applies to a group of one child, and to a child that ends after the joined report, for example after an approval.
- `task_status` and `task_collect` show an ended child at once, also while the service holds its report.
- Held reports are in memory only. A crash loses them, and `aclose()` does not send them.

The core stdio server supplies the report:

- An active run of the parent conversation gets the text as a follow-up, so the model reads it before the run ends.
- Otherwise, the text goes into the pending queue of the conversation at once.
- A full queue of 32 items drops the text and logs a warning. `task_status` still shows the state.

After a report goes into the queue, the service starts a sibling wait for the parent conversation, if no sibling wait of that conversation runs.
The sibling wait delays `child_run.report_queued`, so reports that go into the queue close together start one run.

- The wait ends after `sibling_wait_seconds`, or earlier when no background child of the conversation is `running`. `sibling_wait_seconds` is an argument of `BackgroundChildRuns`, 1 second by default.
- Then the service emits one `child_run.report_queued` with the ID of the last child whose report went into the queue, so the application can start a run. A report of cancelled children only does not count.
- A report that goes into the queue during the wait does not make the wait longer and emits no second event.
- When all reports of the wait come from cancelled children, the service emits no `child_run.report_queued`. The next run of the conversation sends these reports before its prompt.
- A prompt during the wait takes the queued reports, because the wait delays only the event.
- `aclose()` cancels the sibling waits.

An application starts the next run with `AgentRunRequest(continue_pending=True, conversation_id=...)`.
That run sends only the queued reports as its new input. Queued steer content stays in the queue for the next run that does not set `continue_pending`.
The request must not have `prompt`, `answers` or `resume`.
When no report is queued, the server returns the error `nothing_pending` and starts no run. This also applies when steer content is queued.
With an active run, the server returns `conversation_busy`.

### Limits

- `max_background` limits the running and waiting children of one parent conversation. One more start gets a tool failure.
- Running background children and foreground children share the `max_running` slots of the capability. A waiting child holds no slot.
- Each child keeps its profile limits and its profile timeout. The timeout counts only the time in the state `running`.
- `background_limits` is one usage budget for each parent conversation for the life of the service. A child that reaches it ends with `usage_limit`, and the next start gets a tool failure.
- A background child never gets the tools of the child run capability, so it cannot start a child.

### Approvals

A background child that ends deferred moves to the state `deferred`, and the service emits `child_run.deferred`.
The application answers the whole batch with `answer(parent_conversation_id, child_conversation_id, approved=...)`.
An approval resumes the child with every pending approval approved.
A denial resumes the child with every pending approval denied, and the child continues.
A pending call of kind `external` or `question` gets the failed answer of a foreground child.
The parent model does not answer the approvals of a background child.

### Events

The `task` call sends `child_run.started` with `background: true` into the parent stream.
The service publishes the later events to its `ServerEventHub`.
An application reads them from `events.subscribe()`.
The core stdio server writes the events of its `events` hub as `event` responses with a null `request_id`.
[Server event hub](server.md#server-event-hub) describes the hub.

Each service event is a `CapabilityEvent` with these values:

- `conversation_id` and `run_id`: the parent conversation and the parent run that started the child. That run can be over, so a client keys the events by `payload.child_conversation_id`.
- `sequence`: a counter for each child, from 0.
- `capability_id`: `child_runs`. `tool_call_id`: the ID of the starting `task` call. `tool_name`: `task`.

| Event | Payload |
| --- | --- |
| `child_run.progress` | `ChildRunProgress`: `child_conversation_id`, `state`, `usage`, `tool_calls`, `last_tool` and `recent_calls`, at most one time each second for each child |
| `child_run.deferred` | `ChildApproval` |
| `child_run.finished` | `BackgroundChildFinished`: the `ChildRunFinished` fields, `child_conversation_id`, `profile`, `recent_calls` and `reason`, the reason of `cancel_for_profiles` or `null` |
| `child_run.report_queued` | `ChildReportQueued`: `child_conversation_id` |
| `child_run.message` | `ChildMessageSent`: `child_conversation_id`, `message_id`, `sender`, `recipient`, `text` and `reply_to` |

A `ChildMessageSent` has these values:

- `sender` and `recipient`: Relay addresses. One is `main`, and the other one is the child conversation ID.
- `text`: the complete redacted text that the sender wrote, with its line breaks and control characters. A terminal must remove the control characters.
- `reply_to`: the ID of the answered message, or `null`.

The event of a message from a child comes before the `child_run.report_queued` event of that message.
A client that does not know an event name must ignore the event.

`recent_calls` holds one `ChildRecentCall` for each tool call since the last event with `recent_calls`, in call order.
The finished event holds the calls that no progress event sent.
A `ChildRecentCall` has these values:

- `tool_name`: the name of the tool.
- `arguments`: a JSON object. Each string value has at most 200 characters, at any depth. Arguments that are not a JSON object give `{}`.

A call that waits for an approval arrives one time, and not again after the answer.

Text and thinking deltas of a background child stay out of all streams.

### Recovery

- The child journal is durable before each next step, as for a foreground child.
- The `task` start result in the parent history is the durable record of the start.
- The first `list_records`, `collect` or tool call for a parent conversation reads the starts from the parent history. The state and the output come from the last run of each child journal.
- A child with an open run is `lost`. A later `task` call with `resume` closes the lost run and continues the child.
- A child that waits for an answer after a restart continues through a `task` call with `resume`.
- The service does not send the reports again after a restart. A report in the pending queue at a crash is lost.
- A background child stops when the process stops.
