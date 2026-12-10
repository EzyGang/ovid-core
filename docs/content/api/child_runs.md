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
| `limits` | The `AgentUsageLimits` of each child run of this profile |
| `timeout_seconds` | The time limit of one `task` call, 1,800 seconds by default |

The child receives the deps of the parent run, so children and parent share the workspace.
A profile agent must not have tools that ask the user, because a child cannot wait for an answer.
The default timeout of 1,800 seconds fits in a server run timeout of 7,200 seconds.

## Capability

`ChildRunCapability[Deps]` has these fields:

| Field | Meaning |
| --- | --- |
| `profiles` | The child profiles. Give at least one profile. |
| `store_for` | A function that returns the `ChildRunStore` of the children of one parent conversation |
| `max_running` | The maximum number of running children of this capability, 4 by default |
| `max_depth` | The maximum depth of the child tree, 1 by default |

A `ChildRunStore` is a `ConversationJournalStore` that is also a `DeferredToolRequestStore`.

The capability adds a static instruction that lists the profiles with their descriptions, so the list stays in the cached prompt prefix.
A parallel `task` call waits for a free slot when `max_running` children run.
Each child has the depth of its parent plus one, and an agent at `max_depth` does not get the `task` tool.
The default depth of 1 lets only the top-level run start children.

## The task tool

The `task` arguments are `profile`, `prompt` and an optional `resume`.

- An unknown profile asks the model to try again with the valid names.
- `resume` is the child conversation ID of an earlier `task` call. The tool refuses an ID that the store does not hold.
- The tool effect is `external` with `unsafe` replay, because a child can change files. A resume never runs a lost `task` call again.
- The tool timeout is the largest profile timeout plus a grace time of 10 seconds. The default tool timeout of the agent policy does not stop a child.

The child conversation ID is `uuid5(parent_conversation_id, tool_call_id)`.
A new run of the same parent call, for example after an approval, finds the same child.

## Result

`ChildRunResult` has the output text of the child as `content`.
Its `metadata` is a dumped `ChildRunMetadata` with these fields:

- `child_conversation_id`
- `child_run_id`
- `profile`
- `outcome`
- `usage`, the usage of the child
- `duration_ms`

The parent history keeps this metadata, so the parent model can pass `child_conversation_id` as `resume`.

## Outcomes

| Outcome | Cause | `content` |
| --- | --- | --- |
| `completed` | The child ended with an output | The child output |
| `timeout` | The child did not end within `timeout_seconds`, or its run timeout ended it | The last child text |
| `budget` | The child reached its `limits` | The limit message |
| `failed` | The child raised another error | The error message |

One failed child does not end the parent run.
When the parent run is cancelled, the cancellation reaches the child run, and the child journal ends with `cancelled`.
A timeout cancels only the child.

## Events

The tool sends child events into the parent stream as `CapabilityEvent` values with the parent tool call ID.
Each payload is JSON. A client checks the `event` name, because the event union does not type the payloads.

| Event | Payload |
| --- | --- |
| `child_run.started` | `ChildRunStarted`: `child_conversation_id`, `child_run_id`, `profile`, `depth` and the first 4,096 characters of the prompt |
| `child_run.event` | One child `ToolCallEvent`, `ToolResultEvent`, `ToolDeferredEvent`, `UsageUpdateEvent` or `ProviderRetryEvent` |
| `child_run.finished` | `ChildRunFinished`: `outcome`, `usage`, `duration_ms` and the first 4,096 characters of the output |

Text and thinking deltas of the child stay out of the parent stream.
A `task` call that defers the parent sends no `child_run.finished` event.

## Approvals

This path runs only when a child tool asks for approval.
A profile agent without approvals runs every call without a parent deferral.

1. The child run ends deferred, and the store keeps its pending calls.
2. The tool raises `ToolApprovalRequired`. Its metadata holds `child_run`, a dumped `ChildApproval`.
3. The parent run ends deferred with one approval for the `task` call.
4. When the application approves the call, the tool resumes the same child with every pending approval approved.
5. When the application denies the call, the child keeps its pending calls.

`ChildApproval` holds the child conversation ID, a one-line `summary` and one `ChildPendingCall` for each pending call.
A `ChildPendingCall` holds the tool name, the arguments and the approval reason.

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
