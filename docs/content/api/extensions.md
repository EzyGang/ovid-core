# Tools and capabilities

## Tool values

Import from `ovid_core.tools.models`.

### `ToolApproval`

- `required: bool = False`
- `reason: str | None = None`
- `metadata: dict[str, JsonValue] = {}`

The approval value controls the Pydantic AI tool definition.
When `required=True`, the run pauses before the tool runs.
The run returns a `DeferredRunResult` with one `approval` request for the call.
The request carries the call arguments and this `ToolApproval` value, which includes `reason`.
The application approves or denies the exact call in the next run.
[Deferred runs](agents.md#deferred-runs) shows the resume step.

Set `AgentDefinition.tool_approval` to override this value for every Ovid tool in one agent.
For example, `ToolApproval(required=False)` removes all approval pauses for Ovid tools.
The normal workspace and tool checks still apply.

The override does not change tools from a Pydantic AI capability passthrough.

### `ToolEffect`

- `kind: Literal['read', 'workspace_write', 'external'] = 'external'`
- `replay: Literal['safe', 'unsafe'] = 'unsafe'`

The effect value tells which changes a tool can make and whether a second run of the same call is safe.
The default is the most conservative value.
[Declaring tool effects](#declaring-tool-effects) explains how to set it.

### `ToolResult`

- `content: JsonValue` contains the result that the model receives.
- `metadata: dict[str, JsonValue] = {}` contains non-secret result data for the application.
- `files: tuple[ToolFile, ...] = ()` contains files that the model receives in the tool result.

The model receives only `content`.
A string arrives as the same text, without JSON quotes or escapes.
Other JSON values arrive as JSON.

Metadata never reaches the model.
Ovid Core stores it in `ToolReturnPart.metadata` and streams it in `ToolResultEvent.metadata`.
Empty metadata is stored as `None`.

Earlier releases sent the model a JSON object with `content` and `metadata`.
To migrate a tool, put each fact that the model needs in `content`, for example a truncation notice or a count of failed targets.
A user interface that read the metadata from that object must read `ToolResultEvent.metadata` or `ToolReturnPart.metadata`.
Stored history from earlier releases stays valid, and its tool return `content` keeps the old object.

`ToolFile` is the discriminated union of `ImageUrl`, `AudioUrl`, `VideoUrl`, `DocumentUrl`, and `BinaryContent`.
Import it from `ovid_core.messages`.
`BinaryContent.data` takes text in the standard Base64 alphabet, with `+` and `/`.

```python
import base64

from ovid_core.messages import BinaryContent
from ovid_core.tools import ToolResult


def screenshot_result(raw: bytes) -> ToolResult:
    image = BinaryContent(data=base64.b64encode(raw), media_type='image/png')

    return ToolResult(content='ui.png, 1280x720', files=(image,))
```

Pydantic AI sends the files in the tool result, after `content`.
When the model profile says that the model cannot read a file, Pydantic AI sends a note in its place, for example `File 9b002b (image/png, 12 bytes) was not sent: this model cannot read images.`
The note changes only that request, and the run continues.
The stored history keeps the file.

A result with files has a different stored shape.
`ToolReturnPart.content` and `ToolResultEvent.content` are a JSON array with `content` first and one file object for each file.
The file objects use the serialized form of Pydantic AI, with a `kind` such as `image-url` and `data` in the URL-safe Base64 alphabet.
[Tool return content with files](runtime.md#tool-return-content-with-files) gives this form.
A client that reads files from `ToolResultEvent.content` must use this form.

Ovid Core does not resize, convert, or limit files.
The tool must keep each file small, because the stored history and each `ToolResultEvent` contain the Base64 text of the file.

## Deferred tool values

Import from `ovid_core.tools` or `ovid_core.tools.deferred`.
All values are frozen Ovid models that serialize to JSON.

### `DeferredToolRequest`

One tool call that waits for the application.

- `tool_call_id: str`
- `tool_name: str`
- `arguments: dict[str, JsonValue]` contains the arguments that the tool would get. They differ from the arguments of the model when a hook changed them.
- `kind: DeferredToolKind` is `approval`, `external`, or `question`.
- `approval: ToolApproval | None` is the effective `ToolApproval` when the approval setting of the tool, a hook or a permission policy caused the pause.
- `metadata: dict[str, JsonValue] | None` is the metadata of `ToolApprovalRequired` or `ToolDeferred`.

`approval` is `None` for a call that raised `ToolApprovalRequired`.
It is also `None` for a tool from a Pydantic AI capability passthrough.

### `DeferredToolRequests`

- `calls: tuple[DeferredToolRequest, ...]` contains at least one call. The call IDs are unique.

`resume(answers)` takes a mapping from call ID to answer and returns `DeferredToolResume`.
Use this method to build the resume input.

`check_answers(answers)` raises `DeferredToolAnswerError` when an answer names a call that is not pending or does not match the call kind.
It accepts answers for only some of the calls.
[Inline deferred answers](#inline-deferred-answers) uses it.

### Answers

`DeferredToolAnswer` is the discriminated union of these models:

| Model | `kind` | Answers a call of kind | Result |
| --- | --- | --- | --- |
| `ToolCallApproved()` | `approved` | `approval` | The tool runs with `ToolExecutionContext.approved=True`. |
| `ToolCallDenied(message='The tool call was denied.')` | `denied` | `approval` | The tool does not run. The model receives `message` with outcome `denied`. |
| `ToolCallReturned(value)` | `returned` | `external`, `question` | The model receives the JSON `value` with outcome `success`. |
| `ToolCallFailed(message)` | `failed` | `external`, `question` | The model receives `message` with outcome `failed`. |

An answer cannot change the call arguments, and an approval covers only the arguments of the request.

### `DeferredToolResume`

- `requests: DeferredToolRequests`
- `answers: dict[str, DeferredToolAnswer]`

The model checks the answers against the requests each time it is built, also from JSON.
It raises `DeferredToolAnswerError` in these conditions:

- A pending call has no answer.
- An answer names a call that is not pending.
- An answer does not match the call kind. For example, a `ToolCallReturned` cannot answer an `approval` call.

### `InterruptedRunResume`

- `kind: Literal['interrupted'] = 'interrupted'`

Pass this value as `resume` to continue a run that stopped without pending calls.
The run has no prompt.
[Interrupted runs](agents.md#interrupted-runs) describes the run.

## Tool contracts

Import from `ovid_core.tools.base`.

### `ToolExecutionContext[Deps]`

Frozen dataclass with:

- `run: RunContext[Deps]`
- `tool_call_id: str`
- `approved: bool = False`
- `approval_metadata: JsonValue = None`
- `events: ToolEventSink | None = None`
- `script_call: bool = False`
- `redactor: SecretRedactor = SecretRedactor()`

`approved` is `True` when the application approved this call with `ToolCallApproved` or a Pydantic AI capability approved it.
`approval_metadata` holds the metadata of the request that the user approved, or the metadata that a Pydantic AI capability supplies with an approval.
`script_call` is `True` when a `run_code` script made the call.
`redactor` holds the known secret values of the agent. Use it in a tool that cuts a text or writes a file, because the adapter can redact only the complete result. [Secret redaction](agents.md#secret-redaction) describes it.

The context has two async methods that send events into the stream of the run:

- `await context.report_progress(message, *, progress=None, data=None)` sends a `ToolProgressEvent`.
- `await context.emit(event, payload)` sends a `CapabilityEvent` with the `event` name and the JSON `payload`.

Both methods call the same method of `events`.
When `events` is `None`, both methods do nothing, because no stream can receive the event.
A context that a test or the application builds without `events` thus runs the tool without changes.
The Pydantic AI adapter supplies `events` for each Ovid tool call.
A run without a stream accepts the events and does not show them.
Sync code cannot send events, because both methods are async.
[Events](runtime.md#tool-progress-and-capability-events) describes the stream events.

`context.enqueue(content, *, priority='asap')` sends user content to the model during the run.
`content` is a `str` or a sequence of `UserContent` items.

- `priority='asap'` puts the content into the next model request, directly after the return of this call.
- `priority='when_idle'` waits until the model would end the run, and then gives the model one more turn.

The method returns the `enqueue_id` of the `MessagesEnqueuedEvent` that the stream emits when the content enters the history.
It returns `None` when `events` is `None`, because no run can receive the content.

### `ToolEventSink`

A protocol with these methods:

- `async report_progress(message: str, *, progress: float | None = None, data: JsonValue = None) -> None`
- `async emit(event: str, payload: JsonValue) -> None`
- `enqueue(content: str | Sequence[UserContent], *, priority: EnqueuePriority) -> str | None`

`EnqueuePriority` is `Literal['asap', 'when_idle']`.

The Pydantic AI adapter implements the events with Pydantic AI `RunContext.emit`, and `enqueue` with `RunContext.enqueue`.
Pydantic AI accepts only a capability event from a tool of a deferred capability.
The adapter therefore sends a capability event for such a tool and a custom event for all other tools.
The stream gives the same Ovid event for both.

### `BaseTool[Deps, Args, Result]`

Subclass this abstract base and define:

```python
class MyTool(BaseTool[Deps, ArgsModel, ResultModel]):
    id: str
    description: str
    args_type: type[ArgsModel]
    result_type: type[ResultModel]
    approval: ToolApproval = ToolApproval()
    effect: ToolEffect = ToolEffect()
    timeout_seconds: float | None = None
    defer_loading: bool = False
    presentation: ToolPresentation = ToolPresentation()
    scriptable: ClassVar[bool] = True
    script_result_type: ClassVar[type[BaseModel] | None] = None

    access: CallAccess = CallAccess()

    def get_idempotency_key(self, arguments: ArgsModel) -> str | None: ...

    async def describe_access(self, context: ToolExecutionContext[Deps], arguments: ArgsModel) -> CallAccess: ...

    async def execute(
        self,
        context: ToolExecutionContext[Deps],
        arguments: ArgsModel,
    ) -> ResultModel: ...
```

`Args` must inherit Ovid `BaseModel`. `Result` must inherit `ToolResult`.

`ToolPresentation` optionally supplies an effective `wire_name`, `input_format`, and Lark `ToolGrammar`. `id` remains
the stable Ovid identity. Effective wire-name collisions fail deterministically. Each advertised `ToolsetTool` retains
the exact bound Ovid tool instance, so a call from an earlier model step cannot dispatch to a later dynamic definition.
JSON schema input remains the fallback when the provider or supported Pydantic AI API cannot advertise text grammar.

`build_descriptor(source=..., approval=...)` returns the effective `AgentToolDescriptor` used during agent preparation.
The descriptor applies the effective wire name and optional agent-wide approval override.
It also copies `effect`.
A tool with `scriptable = False` is never callable from a `run_code` script. The adapter then sets the tool metadata key `ovid_scriptable` to `False`. See [Run tools from code](../guides/code-mode.md).
A tool with a `script_result_type` returns `ToolResult(content=<model>.model_dump(mode='json'))` when `context.script_call` is `True`, and the `api` function of the sandbox shows the model as the return type. See [Structured script results](../guides/code-mode.md#structured-script-results).

The adapter validates tool input and output. It also applies approval policy, timeouts, and tool failure results.
[Tool hooks](#tool-hooks) run around every tool of the agent.

### Declaring tool effects

Each tool declares its effect so that recovery, replay, and checkpoint features can make safe decisions.
These features must know if a tool changes the workspace or the world outside the workspace.
They must also know if the same call can run again after an interruption.
The effect value only describes the tool.
It does not change approval, execution, or persistence.

Use these `kind` values:

- `read`: the tool reads data and changes nothing.
- `workspace_write`: the tool changes files or state that the application owns, such as the workspace or the todo list.
- `external`: the tool can change something outside the application, for example a process, a network service, or a message queue.

Use these `replay` values:

- `safe`: a second run of the same call with the same arguments gives the same result, or fails without a change.
- `unsafe`: a second run can repeat or change an effect.

Declare the effect as a class attribute, the same way as `approval`:

```python
from ovid_core.tools import BaseTool, ToolEffect


class ReadNoteTool(BaseTool[AppDeps, ReadNoteArgs, ReadNoteResult]):
    id = 'read_note'
    description = 'Read one note.'
    args_type = ReadNoteArgs
    result_type = ReadNoteResult
    effect = ToolEffect(kind='read', replay='safe')
```

A tool that does not declare an effect gets `ToolEffect()`, which is `external` and `unsafe`.
This default prevents a replay of a tool that nobody labelled.

`get_idempotency_key(arguments)` returns `None` by default.
Override it to return a stable key when the tool can detect a call that it already completed.

The adapter writes the effect to `ToolDefinition.metadata['ovid_effect']` as JSON, next to `ovid_approval`.
Pydantic AI capabilities, for example in `before_tool_execute`, can read this value.

`resolve_effect(tool_def)` from `ovid_core.adapters.pydantic_ai` returns the `ToolEffect` of any Pydantic AI `ToolDefinition`.
The function takes a Pydantic AI type, so it is part of the adapter.
It uses these rules in this order:

1. A valid `ovid_effect` value gives that effect.
2. MCP annotations in `metadata['annotations']` with `readOnlyHint=True` give `kind='read'`.
3. MCP annotations with `readOnlyHint=True` and `idempotentHint=True` give `kind='read'` and `replay='safe'`.
4. All other tools get the default `external` and `unsafe` effect.

An invalid, partial, or wrongly typed value gives the default and does not raise an error.

**Warning:** A wrong label can mark a tool as safe to run again.
Then a replay can repeat a write or an external action.
Use `replay='safe'` only when a second run cannot cause a new change.
MCP annotations come from the MCP server, so a wrong hint from the server has the same risk.

### Declaring what a call reaches

A permission policy needs to know which files, commands and resources a call reaches.
Set the class attribute `access` when each call reaches the same things, and override `describe_access` when it depends on the arguments.
The default `CallAccess()` is unknown, so the call asks in each mode except `yolo`.
[Declare what a tool reaches](../guides/control-permissions.md#declare-what-a-tool-reaches) describes the entries.

### Tool failure results

By default, a tool failure does not stop the run.
The adapter returns the failure to the model as a tool result.
The model can then correct the call or continue with a different step.

| Failure | Result outcome | Result text | Uses the retry budget |
| --- | --- | --- | --- |
| The arguments do not match `args_type`. | `retried` | `Invalid arguments for tool '<name>':` and one `<field>: <message>` line for each error | Yes |
| The tool raises `ToolRetryError`. | `retried` | The error text | Yes |
| The model calls an unknown tool name. | `retried` | The Pydantic AI message that lists the available tools | Yes |
| The tool raises `ToolExecutionError`. | `failed` | The error text | No |
| The tool does not complete in `timeout_seconds`. | `failed` | `Tool '<name>' timed out after <seconds>s` | No |
| The tool returns a value that does not match `result_type`. | `failed` | `Tool '<name>' returned an invalid result` | No |
| The tool raises a different exception. | `failed` | `Tool '<name>' failed: <exception type>: <exception text>` | No |
| A `handle_after_tool` or `handle_tool_error` hook raises an exception. | `failed` | `Tool call failed: hook <hook class> failed.` | No |

`<name>` is the tool name that the model called.
This name is `ToolPresentation.wire_name` when the tool sets it, and the tool `id` otherwise.

Raise `ToolExecutionError` when the call cannot succeed, for example when a file does not exist.
Raise `ToolRetryError` when the model can correct the arguments and call the tool again.

```python
from ovid_core.errors import ToolExecutionError, ToolRetryError


async def execute(self, context, arguments):
    if not arguments.path.is_absolute():
        raise ToolRetryError('path must be absolute')
    if not arguments.path.exists():
        raise ToolExecutionError(f'file not found: {arguments.path}')
    ...
```

`AgentRetryPolicy.tools` is the retry budget of each tool.
Each `retried` result of a tool uses one unit of the budget of that tool.
A successful call of the tool restores the budget.
When a tool has no budget left, the next `retried` result stops the run with `AgentRunError`.
A `failed` result does not use the budget.
Thus only the usage limits, such as `AgentUsageLimits.requests`, stop a model that repeats a failed call.

The adapter truncates each result text to `AgentRetryPolicy.error_max_chars` characters.
A truncated text ends with `... [truncated]`, and the limit includes this marker.

**Security:** The exception text goes to the model provider and into the stored conversation history.
Do not put credentials, tokens, or other secret values in an exception that a tool raises.
`AgentDefinition.redactor` removes only the values that it knows.
The text of an unexpected exception can contain file paths or request data.

These conditions always stop the run, because the model cannot correct them:

- Cancellation. `asyncio.CancelledError` propagates unchanged.
- Pydantic AI supplies no tool call ID, no run identity, or invalid run identity.
- The application supplies approval metadata that is not a JSON value.
- Pydantic AI calls a tool through an adapter that did not advertise the tool.

The last three conditions raise `ToolExecutionError`.

Set `AgentRetryPolicy(tool_failures='raise')` to stop the run on each tool failure.
In this mode the adapter raises `ToolValidationError`, `ToolExecutionError`, or `ToolTimeoutError`.
The message of an unexpected exception is then `Tool '<id>' failed`, and the original exception is the cause.
The messages of these errors contain the tool `id`, not the wire name.

These rules apply to Ovid tools.
Pydantic AI owns the failure behavior of MCP tools and of tools from a Pydantic AI capability passthrough.

### Ask for approval or defer a call

A tool can pause the run at run time.
Raise one of these exceptions from `ovid_core.errors` in `execute`:

- `ToolApprovalRequired(metadata=None)` asks the application to approve the call.
- `ToolDeferred(metadata=None, kind='external')` gives the call to the application, which supplies the result.

`metadata` is an optional JSON object.
The request of the call carries it in `DeferredToolRequest.metadata`.
Set `kind='question'` when the call asks the user for content instead of work outside the agent.

```python
from ovid_core.errors import ToolApprovalRequired


async def execute(self, context, arguments):
    if arguments.amount > 100 and not context.approved:
        raise ToolApprovalRequired(metadata={'amount': arguments.amount})
    ...
```

When the application approves the call, the tool runs again with `context.approved=True`.
When the application answers a `ToolDeferred` call, the tool does not run again.
The model receives the answer as the tool result.

A deferral is not a failure.
Both exceptions pause the run in the `'return'` and the `'raise'` failure modes.
A deferral does not use the retry budget, and `handle_tool_error` does not run for it.
The adapter also passes the Pydantic AI exceptions `ApprovalRequired` and `CallDeferred` through in both modes.

The tool hooks run in this order:

- `handle_before_tool` runs before each start of the tool. This includes the start that raises the exception and the approved start.
- `handle_tool_start` runs after them, when no hook, no [permission policy](../guides/control-permissions.md) and no missing approval stops the call.
- `handle_after_tool` runs only when the tool returns a valid result.
- Without a permission policy, no hook runs for a call that waits because the tool definition requires approval. That call starts only after approval.

A hook can also ask for approval. It returns `RequireApproval`, as [Tool hooks](#tool-hooks) describes.

### `BaseToolset[Deps]`

Define `id` and implement `async get_tools(context) -> Sequence[BaseTool[Deps, Any, Any]]`. Lifecycle methods have no-op defaults and may be overridden:

- `prepare_for_run(context) -> BaseToolset[Deps]`
- `prepare_for_step(context) -> BaseToolset[Deps]`
- `__aenter__() -> Self`
- `__aexit__(exception_type, exception, traceback) -> bool | None`

`build_descriptor(source=..., approval=None)` returns the dynamic `AgentToolsetDescriptor` used during agent preparation.
Set the class attribute `approval` to declare one `ToolApproval` for all members of the toolset.
The default is `None`, which means that the toolset declares no approval.
When you give the `approval` keyword, the descriptor uses it instead of the class attribute.
The agent factory gives `AgentDefinition.tool_approval` as this keyword, as it does for each tool.
The descriptor approval is a declaration only. Each member tool still controls its approval at run time.

## Tool hooks

Import `BaseToolHook[Deps]` from `ovid_core.hooks.base`.
Import `ToolCall`, `Proceed`, `Deny`, `RequireApproval`, and `ToolDecision` from `ovid_core.hooks.models` or `ovid_core.hooks`.
Override any async method:

```python
async def handle_before_tool(self, context, call) -> ToolDecision | None: ...
async def handle_tool_start(self, context, call) -> None: ...
async def handle_after_tool(self, context, call, result) -> ToolResult | None: ...
async def handle_tool_error(self, context, call, error) -> ToolResult | None: ...
```

Each default does nothing and changes nothing.
`ToolDecision` is `Proceed | Deny | RequireApproval`.

The hooks run for every tool of the agent:

- Ovid tools.
- MCP tools.
- Tools from a [Pydantic AI capability passthrough](#pydantic-ai-capability-passthrough), for example Pydantic AI Harness tools.

The Pydantic AI adapter runs the hooks in one Pydantic AI capability.
The capability wraps the execution of each tool with `wrap_tool_execute`.

### Hook context and tool call

`context` is the `ToolExecutionContext` of the call.
The adapter builds it for every tool source.
`context.approved` is `True` when the application approved the call.
`context.events` is the same kind of `ToolEventSink` that the tool gets for the call.
Thus a hook can call `report_progress`, `emit`, and `enqueue`, also for a nested call of a `run_code` script.
`context.enqueue` returns `None` when no run receives the content.

`call` is a `ToolCall` with these fields:

| Field | Value |
| --- | --- |
| `tool_name` | The tool name that the model called. |
| `tool_call_id` | The ID of the call. |
| `arguments` | The validated arguments as a JSON object. |
| `tool_id` | The Ovid tool `id` for an Ovid tool. `None` for other tools. |
| `capability_id` | The ID of the capability that owns the tool, or `None`. |
| `source` | `'ovid'`, `'mcp'`, or `'external'`. |
| `effect` | The [`ToolEffect`](#tooleffect) that `resolve_effect` gives for the tool definition. The default is `ToolEffect()`. |

The adapter sets `source` with these rules:

- `'ovid'`: the Ovid toolset adapter supplies the tool.
- `'mcp'`: the tool definition metadata has the `annotations` and `meta` keys. `MCPToolset` writes these keys for each MCP tool.
- `'external'`: all other tools, for example passthrough, Pydantic AI Harness, and third-party plugin tools.

For an MCP tool, `effect` comes from the hints of the server, and a server can give a wrong hint.

`call.parse_arguments(args_type)` validates `arguments` with an Ovid `BaseModel` and returns the model.
It raises `ValidationError` when the arguments do not match.

```python
from ovid_core.hooks import BaseToolHook, RequireApproval, ToolCall, ToolDecision


class TransferLimitHook(BaseToolHook[AppDeps]):
    async def handle_before_tool(self, context, call: ToolCall) -> ToolDecision | None:
        if call.tool_id != 'transfer':
            return None

        arguments = call.parse_arguments(TransferArgs)
        if arguments.amount <= 100:
            return None

        return RequireApproval(reason='Large transfer', metadata={'amount': arguments.amount})
```

### Hook scope and order

- Hooks in `AgentDefinition.hooks` apply to every tool.
- Hooks in `CapabilityContributions.agent_hooks` apply to every tool. A plugin capability uses them to see every tool call, also when the capability has no tools.
- Hooks in `CapabilityContributions.hooks` apply only to the tools of that capability.
- A tool without a capability gets only the hooks that apply to every tool.

The `agent_hooks` of a deferred capability apply only after the model loaded the capability, the same as its tools.

The adapter finds the capability of a tool with these rules:

1. An Ovid tool from a capability has the capability ID in `ToolDefinition.metadata['ovid_capability_id']`.
2. For other tools, the adapter uses `ToolDefinition.capability_id`. Pydantic AI writes this value for each tool of a passthrough or MCP capability.
3. A tool from `AgentDefinition.toolsets` has no capability.

A passthrough or MCP capability does not contribute Ovid hooks.
Thus only the hooks that apply to every tool run for its tools, and `call.capability_id` names the capability.

The hooks of `AgentDefinition.hooks` run first.
Then the `agent_hooks` of each capability run, in the order of the capabilities.
Then the `hooks` of the capability that owns the tool run.
Each group runs in registration order, so the order of the hooks is deterministic.

### Decisions of `handle_before_tool`

`handle_before_tool` runs before each start of the tool.
The adapter stops the chain at the first `Deny` or `RequireApproval`.

| Return value | Result |
| --- | --- |
| `None` | The call continues with the current arguments. |
| `Proceed(arguments={...})` | The new arguments go to the next hooks and to the tool. |
| `Deny(message='The tool call was denied.')` | The tool does not run. The model receives `message` as a tool result with the outcome `denied`. The run continues. |
| `RequireApproval(reason=None, metadata={})` | The tool does not run. The run stops with a `DeferredRunResult` that contains one `approval` request. |

The adapter validates the arguments of `Proceed` again with the argument schema of the tool.
For an Ovid tool, the adapter also validates them with `args_type`.
A validation failure denies the call.
The denial message is `Invalid arguments for tool '<name>':` and one `<field>: <message>` line for each error.

The request of a `RequireApproval` decision has these values:

- `kind` is `'approval'`.
- `approval` is `ToolApproval(required=True, reason=reason, metadata=metadata)`.
- `metadata` is the decision metadata, or `None` when the metadata is empty.

The `tool_deferred` event carries `reason` and `metadata`.
When the application approves the call on `resume`, `context.approved` is `True`.
The adapter then ignores each `RequireApproval`, and the tool runs one time.

An approval covers only the arguments that the request showed.
The request shows the arguments after the hooks before this one.
When the arguments after all hooks differ from the approved ones, the call asks again with the reason `The arguments changed after the approval`.

### The start of a tool

`handle_tool_start` runs when nothing can stop the call any more: after each `handle_before_tool`, the permission policy and the approval.
`call.arguments` are the arguments that the tool gets.
Use it for work that must happen only for a call that starts, for example a snapshot of the files.
The method cannot change the call.

### Rewrite a result

`handle_after_tool` runs after each start of the tool that returns a result.
`result` is the current `ToolResult`.
Return a new `ToolResult` to replace the result, or return `None` to keep it.
The next hooks receive the new result.
A rewrite replaces the complete result.

The adapter maps the result of each tool source to a `ToolResult`:

- `content` gets the return value. Each file in the return value goes to `files`.
- `metadata` gets the Pydantic AI `ToolReturn.metadata`.

After a rewrite, the model receives `content` and `files`.
`metadata` stays out of the model request, as it does for an Ovid tool result.

### Recover from a failure

`handle_tool_error` runs when the tool fails.
The first hook that returns a `ToolResult` recovers the call.
The model then receives that result with the outcome `success`.
When no hook recovers the call, the failure continues as [Tool failure results](#tool-failure-results) describes.

`error` is a `ToolExecutionError`:

- An Ovid `ToolExecutionError` gives that error. For example, a timeout gives `ToolTimeoutError`, and a `ToolRetryError` gives that `ToolRetryError`.
- Another exception or an invalid result of an Ovid tool gives `ToolExecutionError("Tool '<id>' failed")`.
- A failure of another tool gives `ToolExecutionError("Tool '<name>' failed")`.

In the last two cases, the original exception is `__cause__`.

`handle_tool_error` does not run for these conditions:

- The arguments are not valid. The tool did not start.
- A Pydantic AI `ModelRetry` or `ValidationError` asks the model to correct the call.
- A tool defers the call. A deferral is not a failure.
- The run is cancelled.

### Hook failures

The adapter fails closed:

- An exception in `handle_before_tool` or `handle_tool_start` denies the call. The message is `Tool call denied: hook <hook class> failed.`
- An exception in `handle_after_tool` or `handle_tool_error` fails the call. The message is `Tool call failed: hook <hook class> failed.`
- The adapter does not catch `asyncio.CancelledError`.

A denial also contains the text of a `ToolExecutionError`, because the hook writes this text for the model.
The adapter redacts the text and limits its length to `error_max_chars`.
The messages do not contain the text of another exception.
After a failed `handle_after_tool`, the original result does not go to the model.
In the `'raise'` failure mode, a failed `handle_after_tool` or `handle_tool_error` raises `ToolExecutionError` with the message.

For `InterruptedRunResume`, the replay check runs outside the hooks.
A stored answer and an UNKNOWN answer come back without a hook call.
An open call that the replay runs again goes through the hooks like a new call.

## Capability contracts

Import from `ovid_core.capabilities.base`.

`CapabilityModelSettings(values={})` carries model-setting contributions.

A capability can supply instructions and model settings as dynamic sources:

```python
type InstructionSource[Deps] = str | Callable[[RunContext[Deps]], str | None | Awaitable[str | None]]
type ModelSettingsSource[Deps] = CapabilityModelSettings | Callable[[RunContext[Deps]], CapabilityModelSettings | None]
```

`CapabilityContributions[Deps]` is a frozen dataclass containing:

- `instructions: tuple[InstructionSource[Deps], ...] = ()`
- `tools: tuple[BaseTool[Deps, Any, Any], ...] = ()`
- `toolsets: tuple[BaseToolset[Deps], ...] = ()`
- `hooks: tuple[BaseToolHook[Deps], ...] = ()`
- `agent_hooks: tuple[BaseToolHook[Deps], ...] = ()`
- `model_settings: ModelSettingsSource[Deps] = CapabilityModelSettings()`
- `resource_schemes: tuple[SchemeHandler, ...] = ()`
- `content_formats: tuple[FormatHandler, ...] = ()`

The `read` tool uses the resource handlers. For the handler contracts, see [Read resources](../guides/read-resources.md).

The adapter calls each callable source before each model request, with the Ovid `RunContext` of that request.
`RunContext.run_step` is `1` for the first model request of a run and increases by one for each next request.
The adapter awaits an instruction source that returns an awaitable.
An instruction source that returns `None` or an empty string adds no text to that request.
A model-settings source that returns `None` adds no settings to that request.
A model-settings source must be synchronous.
The adapter calls a synchronous source on the event loop, so keep it fast and free of blocking I/O.
`PerRunInstructions` wraps an instruction source and calls it once for each run, as [Keep one text for each run](../guides/extend-an-agent.md#keep-one-text-for-each-run) shows.

A source that raises an exception stops the run.
The run fails with the normalized `AgentRunError('Agent run failed')`, and a server commits the partial transcript.
The adapter never drops the instruction silently.

Each stored request message keeps the instruction text that the model received in `AgentMessage.instructions`.
A later run evaluates each source again and does not use the stored text.

`BaseCapability[Deps]` is an immutable, keyword-only dataclass. It contains `id`, optional `description`,
`defer_loading`, `contributions`, and inspectable `AgentServiceRequirement` values. Its default `bind(services)`
validates requirements and returns itself. Stateful capabilities return a frozen bound value whose contributions use
the resolved service providers.
`validate_requirements(services)` checks the requirements and does not bind the capability.

`build_descriptor(source=...)` returns the `AgentCapabilityDescriptor` with the deferred-loading state and the instructions.
Its `instructions` field contains only the static strings.
Its `dynamic_instructions` field counts the callable instruction sources, and it defaults to `0`.
Its `resource_schemes` field contains the scheme names, and its `content_formats` field contains the format handler IDs.

A capability with `defer_loading=True` owns every tool that it contributes, directly or through a toolset.
The model cannot see or call these tools before it loads the capability with the `load_capability` tool.
Pydantic AI refuses an earlier call and tells the model to load the capability.
The first refusal of a tool does not use the tool retry budget.
A tool with `defer_loading=True` that no deferred capability owns stays hidden until tool search reveals it.

All capability IDs, toolset IDs, and effective tool wire names must be unique. Collisions raise
`ExtensionCollisionError`.

## Capabilities from configuration

`OvidConfig.capabilities` holds `CapabilitySpecConfig` values.
`AgentFactory` builds one capability from each spec.
For the spec format and credential references, see [Configuration](configuration.md#capabilityspecconfig).

### Opt-in contract

A `BaseCapability` subclass opts in to configuration with two class methods:

| Method | Default | Meaning |
| --- | --- | --- |
| `get_serialization_name() -> str \| None` | `None` | The name that `CapabilitySpecConfig.type` uses. `None` keeps the type out of configuration. |
| `from_spec(**args: JsonValue \| SecretStr) -> Self` | Calls the constructor with `args` | Builds one capability from the spec arguments. |

Override `from_spec` only when the constructor needs values that JSON cannot express directly.
The constructor or `from_spec` must reject argument values that are not valid.

```python
from dataclasses import dataclass, field

from pydantic import SecretStr

from ovid_core.capabilities import BaseCapability


@dataclass(frozen=True, slots=True, kw_only=True)
class TicketCapability[Deps](BaseCapability[Deps]):
    id: str = field(default='jira.tickets', init=False)
    project: str
    token: SecretStr | None = None

    @classmethod
    def get_serialization_name(cls) -> str:
        return 'jira.tickets'
```

Only a type whose constructor arguments are JSON values can opt in.
A type that needs a runtime object, such as a service, a connection, or a callable, stays code-only.
A `ServiceCapability` subclass gets its service from the agent services during `bind`, so it can opt in.

### Type registry

`AgentFactory` keeps a `CapabilityTypeRegistry` from `ovid_core.capabilities.specs`.
The registry maps each serialization name to one type.
It contains these types:

- The built-in Ovid Core type `RequestBudgetCapability` with the name `request_budget`.
- The types in the `capability_types` argument of `AgentFactory`.

Give the plugin types from `PluginHost.capability_types` and the application types in `capability_types`.
An application type can come from another package, for example `ovid-native`.

```python
from ovid_core import AgentFactory
from ovid_core.plugins import PluginHost, discover_plugins

async with PluginHost.activate(config, discover_plugins()) as plugins:
    factory = AgentFactory(
        config=config,
        credential_resolver=credential_resolver,
        capability_types=(*plugins.capability_types, TicketCapability),
    )
    agent = await factory.build(definition)
```

### Build rules

`prepare` builds the spec capabilities once for each factory, together with the MCP capabilities.
The agent gets the MCP capabilities, then the spec capabilities in configuration order, then the caller capabilities.
The diagnostics show each spec capability with the source `configuration`.
The collision checks of all capabilities also apply to spec capabilities.

The secret of a credential reference stays in a `SecretStr`.
Ovid Core does not put the secret value in an error, a representation, or the diagnostics.

These conditions raise an error:

| Condition | Error | When |
| --- | --- | --- |
| A type has no serialization name. | `ConfigurationError` | `AgentFactory` construction |
| Two types share a serialization name. The message names both types. | `ConfigurationError` | `AgentFactory` construction |
| A spec names an unknown type. The message names the type and the sorted known names. | `ConfigurationError` | `prepare` |
| A credential reference names a credential that is not in `OvidConfig.credentials`. | `ConfigurationError` | `prepare` |
| A credential reference is present and the factory has no `credential_resolver`. | `CredentialError` | `prepare` |
| The resolver cannot resolve the credential. | `CredentialError` | `prepare` |
| `from_spec` raises an exception. The message names the type, and the error keeps the cause. | `ConfigurationError` | `prepare` |

Ovid Core does not load Pydantic AI capabilities from configuration.
Wrap a Pydantic AI capability with `wrap_pydantic_ai_capability()` in code.

## Pydantic AI capability passthrough

`wrap_pydantic_ai_capability` is the supported path for Pydantic AI and Pydantic AI Harness capabilities.
`AgentDefinition.capabilities` takes only Ovid capabilities. Import `wrap_pydantic_ai_capability` from
`ovid_core.adapters.pydantic_ai`. It accepts a Pydantic AI `AbstractCapability` and returns an Ovid `BaseCapability` that
the default compiler recognizes:

```python
from pydantic_ai_harness.planning import Planning

from ovid_core.adapters.pydantic_ai import wrap_pydantic_ai_capability
from ovid_native.search import SearchCapability


capabilities = (
    SearchCapability[AppDependencies](),
    wrap_pydantic_ai_capability(Planning()),
)
```

The default Pydantic AI compiler passes the source capability to Pydantic AI. Its instructions, toolsets, native tools,
model settings, deferred loading, ordering, `for_agent`, `for_run`, and lifecycle hooks keep their upstream behavior. This
also lets Pydantic AI Harness capabilities run beside Ovid Native capabilities.

The descriptor of the returned capability lists the static instruction strings of the source capability. It counts the
instruction functions in `dynamic_instructions`.

An always-available capability without an explicit ID receives a stable snake-case class ID. Ovid does not change the
source capability. `wrap_pydantic_ai_capability` wraps it in an upstream `WrapperCapability` that has the generated ID, and the
tools of the source capability carry that ID as their capability ID. Deferred capabilities require an explicit upstream
ID because message history must refer to a stable value. Explicit IDs must be non-empty and trimmed. Ovid rejects
collisions between passthrough and Ovid capability IDs.

Ovid does not rename tools. A tool name that a passthrough capability shares with another tool raises
`ExtensionCollisionError` when Pydantic AI lists the tools for a model step. The message names the tool and both sources.
To resolve the clash, set `wire_name` on the Ovid tool, set the MCP `namespace`, or use the upstream toolset methods
`.prefixed()` and `.renamed()` or the upstream capability method `.prefix_tools()`.

Passthrough does not convert upstream tools into Ovid `BaseTool` values. Ovid approval metadata,
tool-result validation, service requirements, and Ovid tool timeout policy do not apply to those upstream tools. The
source capability keeps its own Pydantic AI behavior. Applications must install its optional dependencies and own any
resources it opens.
Ovid [tool hooks](#tool-hooks) apply to those upstream tools.

Capabilities that replace model selection, add message or event values outside Ovid's normalized unions, or impose
durable-execution rules may conflict with Ovid routing, diagnostics, persistence, streaming, or per-run usage tracking.
Test those combinations through the public Ovid run and stream APIs. A custom `AgentCompiler` must implement this
adapter-specific port itself.

## Agent service contracts

Import these values from `ovid_core.services`:

- `AgentServiceKey`
- `AgentServiceRef`
- `AgentServiceBinding`
- `AgentServiceRequirement`
- `AgentServices`

A namespaced ID and positive API version identify each key.
References add an identifier name.
The immutable registry rejects duplicate bindings.
It validates declared runtime value types.
Requirements can also name mandatory provider features.

`AgentDefinition.services` defaults to an empty registry. `AgentFactory` validates and binds capabilities once before
compilation. Missing or incompatible services raise narrow `AgentServiceError` subclasses during construction.

### Service versions

A request matches a binding when the ID, the name and the API version are equal.
A binding can also support older API versions.
Set `AgentServiceBinding.compatible_versions` to the older versions that the value still supports.
Each value must be positive and lower than the API version of the key.
The default is an empty set.

```python
binding = AgentServiceBinding(
    ref=AgentServiceRef(key=AgentServiceKey(id='acme.notebook', api_version=3)),
    value=notebook,
    provider='acme',
    compatible_versions=frozenset({2}),
)
```

This binding satisfies a request for version 3 or version 2.
`AgentServices.get_binding` returns the same binding for both versions, and its `ref` shows version 3.
The diagnostics show each capability that requests version 3 or version 2 as a consumer of this binding.

Ovid Core does not check that the value supports the older versions.
Name a version only when the value still has all members of that version.

Two bindings with the same ID and name cannot offer the same version.
This rule includes the versions in `compatible_versions`.
A collision raises `AgentServiceCollisionError`, and the message names the version.

When no binding offers the requested version, `AgentServiceMissingError` names the available versions:

```text
Service 'acme.notebook' API 1, name 'default' is not bound; available API versions: [2, 3]
```

The message names no versions when no binding has the requested ID and name.

### Workspace root service

Import `WorkspaceRoot` and `WORKSPACE_ROOT_SERVICE_KEY` from `ovid_core.workspace_root`.
The service gives only the root folder of the workspace.
Use it when a capability does not need the complete workspace session.

`WorkspaceRoot` is a protocol with one read-only property, `root: Path | None`.
The value is `None` for a workspace without a root folder.
The key has the ID `ovid_core.workspace_root` and API version 1.

The application must bind the service.
A `NativeWorkspaceSession` from `ovid-native` satisfies the protocol:

```python
from ovid_core.services import AgentServiceBinding, AgentServiceRef, AgentServices
from ovid_core.workspace_root import WORKSPACE_ROOT_SERVICE_KEY

ref = AgentServiceRef(key=WORKSPACE_ROOT_SERVICE_KEY)
services = AgentServices((AgentServiceBinding(ref=ref, value=workspace, provider='app'),))
root = services.resolve(ref).root
```

## Explicit plugin factories

`PluginRegistrar` records namespaced factories for service providers, service configurators, and capabilities.
`PluginHost.activate()` commits the registrations of each enabled plugin into `PluginHost.registrar`.
Registration does not activate a factory.
Applications select IDs with `select_service_factories(...)` and `select_capability_factories(...)`.
Invalid selections raise `PluginError`.
This includes unknown, empty, duplicate, and incompatible selections.

Provider factories receive `PluginActivationContext` and application-selected JSON configuration.
They return one `AgentServiceBinding`.
Configurators target one selected provider ID and return a configured binding.
They cannot replace an unselected provider.

Capability factories declare `AgentServiceRequirement` values before activation.
They resolve the assembled `AgentServices` from their activation context.
The registry preserves requested order.
Applications can start selected providers deterministically.
They close owned services in reverse order.

Plugin code is trusted executable code.
Installing, discovering, or loading it does not register a provider, configure a service, contribute a capability, or change an agent.
Only `PluginHost.activate()` calls `register` for the plugins that the configuration enables.
For discovery, enable rules, scoped registration, and the lifecycle, see [Plugins](plugins.md).

## Relay

Import Relay contracts and implementations from `ovid_core.relay`.
Relay is off by default.
Only `RelayCapability(connection=connection)` contributes these Relay tools.
[Background child runs](child_runs.md#messages) have their own message tools with the names `relay_send` and `relay_wait`.
`AgentFactory` does not create or configure a connection.
For a task-oriented walkthrough, see [Use Relay between agents](../guides/use-relay.md).

### Values and connection

- `RelayAddress` is a validated opaque non-empty string root.
- `RelayIdentity` contains `address` and `display_name`.
- `RelayMessageId` is a UUID root with `new()`.
- `RelayMessage` contains `id`, `sender`, `recipient`, `content`, timezone-aware `sent_at`, and optional `reply_to`.
- `RelayReceipt` contains `message_id`, `recipient`, and timezone-aware `accepted_at`. It records backend acceptance, not reading or delivery.
- `RelayContact` contains `address` and `display_name`. Relay does not expose presence or lifecycle status.

`RelayConnection` is structurally typed and bound to one `identity`. It defines:

```text
identity: RelayIdentity
set_delivery_handler(handler: RelayDeliveryHandler | None) -> None
await send(recipient, content, reply_to=None) -> RelayReceipt
await wait(sender=None, reply_to=None, timeout_seconds=None) -> RelayMessage | None
await read_pending(retain=False) -> tuple[RelayMessage, ...]
await list_contacts() -> tuple[RelayContact, ...]
```

`RelayDeliveryHandler` is an async callable from `RelayMessage` to `RelayDisposition.ACKNOWLEDGE` or
`RelayDisposition.DEFER`. Acknowledgement consumes the message. Defer, a handler exception, or no handler retains it.
An active matching `wait` takes precedence. Handler work is asynchronous to sender acceptance.

`InMemoryRelay(capacity=100)` is an explicit process-local network.
Call synchronous `create_connection(identity, delivery_handler=None)` for each unique identity.
Connections from the same instance can communicate.
Connections from separate instances cannot communicate.
Each mailbox has a fixed capacity.
It rejects overflow with `RelayCapacityError`.

Relay operations use narrow errors:

- Unknown recipients raise `UnknownRelayRecipientError`.
- Duplicate live addresses raise `RelayAddressInUseError`.
- Full mailboxes raise `RelayCapacityError`.
- Closed connections raise `RelayUnavailableError`.

### Automatic tools

`RelayCapability[Deps](connection=connection)` has the fixed capability ID `relay` and contributes:

| Tool | Arguments | Result | Effect |
| --- | --- | --- | --- |
| `relay_send` | `to`, `message`, optional `reply_to` | accepted `receipt` | `external`, `unsafe` |
| `relay_wait` | optional `sender`, `reply_to`, `timeout_seconds` | one consumed `message` or `None` | `external`, `unsafe` |
| `relay_pending` | `retain=False` | FIFO `messages`, consumed unless retained | `external`, `unsafe` |
| `relay_contacts` | none | registered `contacts` other than self | `read`, `safe` |

When supplied, `reply_to` requires an exact match.
A wait timeout returns `None`.
This includes an immediate check with zero.
Cancellation continues to the caller.
Applications can replace each built-in model-visible description.
They do not need to replace the implementation.

```python
from ovid_core.relay import RelayCapability, RelayToolDescriptions

relay_capability = RelayCapability[AppDeps](
    connection=connection,
    tool_descriptions=RelayToolDescriptions(
        send='Send delegation updates to a known contact.',
        wait='Wait for a correlated delegation response.',
        pending='Read delegation messages not delivered automatically.',
        contacts='List Relay contacts visible to this agent.',
    ),
)
```

These values change only the tool definitions presented to the model. Put broader workflow instructions in
`AgentDefinition.instructions`.


## History processing

`HistoryProcessorCapability[Deps]` accepts an asynchronous `MessageHistoryProcessor[Deps]`.
Before each model request, the processor receives the run context and the normalized Ovid messages.
It returns the effective history.
When it returns the same tuple object, the request keeps its original messages.
A response that the processor creates must have no `run_id`, because only the responses of model requests count in the run usage.

```python
type MessageHistoryProcessor[Deps] = Callable[
    [RunContext[Deps], tuple[AgentMessage, ...]],
    Awaitable[tuple[AgentMessage, ...]],
]
```

The `RunContext` gives `deps`, `run_id`, `conversation_id`, `usage` and `run_step` of the run.

The adapter runs history processing after other request capabilities, so provider-native preprocessing remains authoritative.
Processed history becomes `RunResult.history` and can be committed through `ConversationHistoryStore`.

## Inline deferred answers

`DeferredToolAnswerCapability[Deps]` answers deferred tool calls during the run.
Import it and `DeferredToolAnswerer` from `ovid_core.capabilities`.
The capability requires `id` and an asynchronous `answerer`.
It adds no tools and no instructions.

```python
class DeferredToolAnswerer(Protocol):
    async def __call__(
        self,
        requests: DeferredToolRequests,
        *,
        conversation_id: ConversationId,
        run_id: RunId,
    ) -> Mapping[str, DeferredToolAnswer]: ...
```

The run calls the answerer when a model response has deferred calls.
`requests` contains these calls, with the same fields as a `DeferredRunResult`.
The answerer returns a mapping from call ID to answer for the calls that it can answer.
These rules apply:

- An answer has the same effect as a resume answer. [Answers](#answers) gives the effect of each answer.
- An empty mapping answers no call.
- A call without an answer stays pending. The run ends with a `DeferredRunResult` that contains only the pending calls.
- An answer for a call that is not in `requests` raises `DeferredToolAnswerError`.
- An answer that does not match the call kind raises `DeferredToolAnswerError`.

The Pydantic AI adapter maps the capability to the upstream `HandleDeferredToolCalls` capability.

The first example approves the tools that the user allowed for the conversation.
The application adds a tool name to `allowed` when the user selects an approval for the session.
The other calls stay pending, and the application asks the user about them.

```python
from collections.abc import Mapping

from ovid_core.capabilities import DeferredToolAnswerCapability
from ovid_core.runtime import ConversationId, RunId
from ovid_core.tools import DeferredToolAnswer, DeferredToolRequests, ToolCallApproved


class SessionApprovals:
    def __init__(self) -> None:
        self.allowed: dict[ConversationId, set[str]] = {}

    async def __call__(
        self,
        requests: DeferredToolRequests,
        *,
        conversation_id: ConversationId,
        run_id: RunId,
    ) -> Mapping[str, DeferredToolAnswer]:
        allowed = self.allowed.get(conversation_id, set())

        return {
            call.tool_call_id: ToolCallApproved()
            for call in requests.calls
            if call.kind == 'approval' and call.tool_name in allowed
        }


session_approvals = SessionApprovals()
capability = DeferredToolAnswerCapability(id='session_approvals', answerer=session_approvals)
```

The second example answers every call in a run that has no user.
The run never ends with a `DeferredRunResult`.

```python
from collections.abc import Mapping

from ovid_core.capabilities import DeferredToolAnswerCapability
from ovid_core.runtime import ConversationId, RunId
from ovid_core.tools import DeferredToolAnswer, DeferredToolRequests, ToolCallDenied, ToolCallFailed


async def deny_all(
    requests: DeferredToolRequests,
    *,
    conversation_id: ConversationId,
    run_id: RunId,
) -> Mapping[str, DeferredToolAnswer]:
    del conversation_id, run_id

    return {
        call.tool_call_id: ToolCallDenied(message='No user can approve this call.')
        if call.kind == 'approval'
        else ToolCallFailed(message='No user can answer this call.')
        for call in requests.calls
    }


capability = DeferredToolAnswerCapability(id='headless', answerer=deny_all)
```

## Questions to the user

`AskUserCapability[Deps]` gives the model the `ask_user` tool.
Import it from `ovid_core.capabilities`.
The model gives a `question`, optional `options`, and `allow_free_text`.
The run stops with a deferred call of the kind `question`, and your application shows the question.
Answer it with `ToolCallReturned`, or with `ToolCallFailed` when the user gives no answer:

```python
from ovid_core.capabilities import AskUserCapability
from ovid_core.runtime import DeferredRunResult
from ovid_core.tools import ToolCallReturned

questions = AskUserCapability[None](tool_description='Ask the user about a requirement that is not clear.')

result = await agent.run('Plan the trip.', deps=None)
if isinstance(result, DeferredRunResult):
    [call] = result.requests.calls
    answers = {call.tool_call_id: ToolCallReturned(value=input(str(call.arguments['question'])))}
    result = await agent.run(resume=result.requests.resume(answers), deps=None, messages=result.history)
```

Set `unattended_answer` for a run that has no user.
Then the tool returns this text at once and the run does not stop, for example `Nobody can answer. Choose the safest option.`

The capability has the fixed ID `ask_user`. The tool needs no approval, and a [script](../guides/code-mode.md) cannot call it.

## Request budget

`RequestBudgetCapability[Deps]` warns the model near the request limit and makes the last allowed request a wrap-up.
Import it and `REQUEST_BUDGET_WRAP_UP_PROMPT` from `ovid_core.capabilities`.
The capability has the fixed ID `request_budget` and adds no tools and no instructions.
It has these fields:

- `requests: int` is the request limit of the run. It must be positive.
- `warning_threshold: float = 0.9` is the fraction of `requests` at which the warning starts. It must be greater than 0 and at most 1.
- `wrap_up_prompt: str = REQUEST_BUDGET_WRAP_UP_PROMPT` is the instruction for the last allowed request. It must not be blank.

The default prompt tells the model not to call tools and to report what is done, what remains, and the next step.

The capability does not set the request limit of the run.
`AgentRunPolicy.limits.requests` or the request limit of the `UsageTracker` stops the run.
Set `requests` to the lower of these two values.

The serialization name of the capability is `request_budget`.
Thus configuration can add it with the spec `{'type': 'request_budget', 'args': {'requests': 40}}`.
For the spec rules, see [Capabilities from configuration](#capabilities-from-configuration).

The Pydantic AI adapter maps the capability to two `pydantic-ai-harness` capabilities:

- `WarnNearLimits` gets `requests` as `max_iterations` and `warning_threshold`. Before each model request, it compares the number of completed requests to `requests`. At the threshold, it adds a warning to that request only.
- `WrapUpAtLimits` gets `wrap_up_prompt`. It uses the lower request limit of the run policy and the `UsageTracker`. When only one request remains, it adds the prompt to that request and sets `tool_choice='none'`. The tool definitions stay in the request.

A model that obeys `tool_choice='none'` returns a final answer on the last request, so the run does not raise `UsageLimitError`.

```python
from ovid_core import AgentDefinition, AgentRunPolicy, AgentUsageLimits
from ovid_core.capabilities import RequestBudgetCapability
from ovid_core.routing import ModelRef

REQUEST_LIMIT = 40

definition = AgentDefinition[None, str](
    model=ModelRef(name='primary'),
    deps_type=type(None),
    output_type=str,
    capabilities=(RequestBudgetCapability[None](requests=REQUEST_LIMIT),),
    policy=AgentRunPolicy(limits=AgentUsageLimits(requests=REQUEST_LIMIT)),
)
```

## Tool output limits

`ToolOutputLimitsCapability[Deps]` reduces an oversized tool result when the tool returns it.
History keeps only the reduced result, so later model requests do not send the full text again.
Import the capability and `OutputLimitBand` from `ovid_core.capabilities`.
The capability has the fixed ID `tool_output_limits`.
It has these fields:

- `bands: tuple[OutputLimitBand, ...]` are the size bands for all tools.
- `per_tool: Mapping[str, tuple[OutputLimitBand, ...]] = {}` replaces `bands` for the named tools.
- `artifacts: ArtifactStore` keeps the full text of each spilled result.

An `OutputLimitBand` has three fields:

- `over: PositiveInt` is the size, in characters, at which the band starts.
- `action: Literal['truncate', 'spill']` is the reduction.
- `preview_chars: PositiveInt = 2_000` is the size of the preview that the `spill` action gives to the model.

The size is the length of the model-visible content of the result.
Structured content is measured as JSON with an indent of two spaces.
The band with the largest `over` that the size reaches applies.
A result below all bands does not change.
Tool metadata and files are not counted, and the reduction does not change them.
A `read` result of an `artifact://` URL does not change, because a reduced window would point to a new artifact.

The `truncate` action keeps the start and the end of the text, `over` characters in total, with a marker line between them.
The removed text is lost.

The `spill` action gives the full text to `ArtifactStore.write_artifact`.
The model gets a header with the size of the text, the `artifact://<id>` address, and a `read` call for the address.
After the header, the model gets the start and the end of the text, `preview_chars` characters in total.
When the store raises `OSError`, the `spill` action truncates the text.

The capability contributes the `artifact://<id>` scheme to the `read` tool.
The model can read it only when the agent also has `ReadCapability`.
For the scheme, see [Read resources](../guides/read-resources.md#artifacts).
The capability adds no tool.

The capability has no serialization name, so configuration cannot add it.

The Pydantic AI adapter reduces the result after the tool runs.
It does not reduce the results of the Pydantic AI `load_capability` and `search_tools` tools, because Pydantic AI reads their structured content from history.

### Artifact store

Import `Artifact`, `ArtifactStore`, `FileArtifactStore`, `ArtifactSchemeHandler`, and `get_artifact_id` from `ovid_core.artifacts`.
An `Artifact` has three fields:

- `id: str` is 16 lowercase hexadecimal characters.
- `address: str` is `artifact://<id>`.
- `path: Path` is the local file of the artifact.

`ArtifactStore` is a protocol with three async methods:

- `create_artifact(conversation_id)` reserves a new ID and a file path. The parent folder exists with mode `0o700`. The file does not exist yet.
- `write_artifact(conversation_id, text)` writes the UTF-8 text as a new artifact file with mode `0o600`.
- `find_artifact(conversation_id, artifact_id)` returns the artifact when its file exists for this conversation. It returns `None` for an unknown or malformed ID.

`get_artifact_id(address)` returns the ID of an `artifact://<id>` address, and `None` for every other text.

`FileArtifactStore(root, keep_for=...)` keeps each artifact as `root/<conversation digest>/<id>.txt`.
The conversation digest is the first 32 characters of the SHA-256 hex digest of the conversation ID.
Thus another conversation cannot find the artifact.
When the store creates an artifact, it also removes the artifact files older than `keep_for`, at most once an hour.
It does all file work in a worker thread, so it does not block the event loop.

```python
from datetime import timedelta
from pathlib import Path

from ovid_core.artifacts import FileArtifactStore
from ovid_core.capabilities import OutputLimitBand, ToolOutputLimitsCapability

capability = ToolOutputLimitsCapability[None](
    bands=(OutputLimitBand(over=60_000, action='spill'),),
    per_tool={'bash': (OutputLimitBand(over=32_000, action='spill'),)},
    artifacts=FileArtifactStore(Path.home() / '.cache' / 'my-app' / 'artifacts', keep_for=timedelta(days=7)),
)
```

## Prompt cache for Claude

`AnthropicPromptCacheCapability[Deps]` puts Claude cache marks on the tool definitions, the system prompt and the latest turn.
A cache mark is a `cache_control` field (or a Bedrock `cachePoint`) on one block of a request.
Claude bills a cached prefix at a lower price, so each request after the first in a run costs less.
Import the capability from `ovid_core.capabilities`.
Its default ID is `anthropic-prompt-cache`, and it adds no tools and no instructions.
It has these fields:

- `route: Literal['anthropic', 'bedrock', 'openrouter']` selects the Pydantic AI model class that sends the request.
- `ttl: Literal['5m', '1h'] = '5m'` is the time to live of each cache mark.

Use the route `anthropic` for the Anthropic API, Claude on Google Vertex AI and the Claude subscription.
Use the route `bedrock` for Claude on Amazon Bedrock and the route `openrouter` for an OpenRouter `anthropic/` model.
[Provider settings for a model](#provider-settings-for-a-model) selects the route from the model.

Each route contributes three explicit model settings with the value of `ttl`:

| Route | Tool definitions | System prompt | Latest turn |
| --- | --- | --- | --- |
| `anthropic` | `anthropic_cache_tool_definitions` | `anthropic_cache_instructions` | `anthropic_cache_messages` |
| `bedrock` | `bedrock_cache_tool_definitions` | `bedrock_cache_instructions` | `bedrock_cache_messages` |
| `openrouter` | `openrouter_cache_tool_definitions` | `openrouter_cache_instructions` | `openrouter_cache_messages` |

The capability does not set the unified Pydantic AI `cache` setting, so OpenAI requests do not change.
Other model classes ignore the keys of the other routes.
The capability always marks the latest turn, because a request without that mark reads only the tools and the system prompt from the cache.

The default `ttl` is `'5m'`.
A 5-minute cache write costs 1.25 times the input price, and a cache read costs about 0.1 times the input price.
One read after a write therefore saves money.
A 1-hour cache write costs 2 times the input price.

### Mark positions

- Tool definitions: one mark on the last tool without `defer_loading`. Anthropic rejects a mark on a deferred tool.
- System prompt: one mark on the last system block. Pydantic AI can add a second system mark after instructions that change with `on_change='append'`.
- Latest turn: one mark on the last message block.
  The capability does not use the top-level `cache_control` parameter of the Anthropic API.
  Proxies that add their own cache marks, such as CLIProxyAPI, reject a request that has both.

Anthropic accepts at most 4 marks in one request.
The capability uses 3 or 4 marks: tools 1, system 1 or 2, and latest turn 1.
Pydantic AI keeps at most 4 marks and removes the oldest message marks first, so an extra `CachePoint` from the application cannot make a request fail.

### History rewrites

A cache entry matches only an unchanged prefix of tools, system prompt and messages.
Each change writes the changed part and all later parts to the cache again:

- Context compaction rewrites the older turns, so the next request writes the whole history again.
- Anthropic native compaction drops the blocks before the compaction block, so the next request writes the full prompt again.
- Context pruning rewrites the history from the first pruned result. The tool mark and the system mark stay valid.
- A change in the system prompt, for example a new date, writes the system prompt and the whole history again.
- A change in the tool list writes the full prompt again.

```python
from ovid_core import AgentDefinition
from ovid_core.capabilities import AnthropicPromptCacheCapability
from ovid_core.routing import ModelRef

definition = AgentDefinition[None, str](
    model=ModelRef(name='claude'),
    deps_type=type(None),
    output_type=str,
    capabilities=(AnthropicPromptCacheCapability[None](route='anthropic'),),
)
```

## Prompt cache key for OpenAI

OpenAI and the Codex backend cache the start of a prompt without cache marks.
They use the `prompt_cache_key` request field to send requests with the same prefix to the same cache.
`OpenAIPromptCacheKeyCapability[Deps]` sets this field for each request.
Import the capability from `ovid_core.capabilities`.
Its default ID is `openai-prompt-cache-key`, and it adds no tools and no instructions.

The capability contributes the model setting `openai_prompt_cache_key` from the run context.
The value is the SHA-256 hex digest of the conversation ID.
All requests of one conversation use the same key, and the provider does not receive the conversation ID.
A child run has its own conversation ID, so it uses a different key.
Two conversations use different keys, so parallel conversations do not share a cache entry by chance.

Use the capability only with the Pydantic AI OpenAI model classes, which include the Codex subscription model.
Other model classes ignore the setting.
OpenAI documents the key as a routing hint, so the key does not make a cache hit certain.

```python
from ovid_core import AgentDefinition
from ovid_core.capabilities import OpenAIPromptCacheKeyCapability
from ovid_core.routing import ModelRef

definition = AgentDefinition[None, str](
    model=ModelRef(name='gpt'),
    deps_type=type(None),
    output_type=str,
    capabilities=(OpenAIPromptCacheKeyCapability[None](),),
)
```

## Provider settings for a model

The prompt cache and the compaction of a provider depend on the model class, and an application lets its user select the model.
The context of a prepared agent tells which settings the model takes. Two functions turn these facts into capabilities:

```python
from ovid_core.capabilities import (
    ProviderCapability,
    create_native_compaction_config,
    create_prompt_cache_capability,
)

prepared = await factory.prepare(definition)
context = prepared.context
cache = create_prompt_cache_capability(context.prompt_cache, ttl='5m')
compaction = create_native_compaction_config(context.native_compaction, token_threshold=150_000)
native = None if compaction is None else ProviderCapability(id='provider-compaction', config=compaction)
agent = factory.build_prepared(factory.extend_prepared(prepared, tuple(filter(None, (cache, native)))))
```

Each function returns `None` when the model takes no such setting.
`create_native_compaction_config` also returns `None` for a threshold that the provider refuses. Anthropic accepts no threshold below 50,000 tokens.
With `token_threshold=None`, only a model with the value `'openai'` gets a compaction, because OpenAI then selects the threshold.

**Note:** Nobody tested the two functions for a gateway or a reseller, for example OpenRouter or Bedrock, with a real account.
Make one request with your own account before you depend on such a model.

## Prompt prefix change log

The compiler adds a capability that records which part of a request breaks the cached prefix.
After each model request, the capability cuts the request into ordered pieces:

1. The model name.
2. The tool definitions that the model class sends, sorted, with their visibility, and the native tools.
3. The system prompt: the leading system prompt parts of the first message, then the text of the instruction parts.
   Every Pydantic AI model class sends these leading parts in the provider system field. Pydantic AI adds its framing announcement there when a history first needs it, for example after a capability load.
4. One piece for each message, with its kind and its parts. The piece ignores the part timestamps and the leading system prompt parts of the first message.

The capability reads the messages after Pydantic AI prepares them for the model class.
Thus parts that never reach a provider, such as an instruction baseline, are not in the pieces.

The capability keeps a 16-byte BLAKE2b digest of the canonical JSON of each piece.
It keeps the digests of the last request for each pair of conversation ID and model name, in memory, for the life of the compiled agent.
When a request does not start with all pieces of the previous request, the capability emits one `CapabilityEvent` with the event `ovid.prompt_prefix_changed`.
A request that only adds messages at the end emits no event.

The payload has these fields:

| Field | Value |
| --- | --- |
| `step` | The run step of the request. |
| `piece` | The first changed piece: `model`, `tools`, `instructions` or `message`. |
| `message_index` | The index of the changed message, or `null` for the other pieces. |
| `role` | The kind of the changed message, `request` or `response`, or `null` for the other pieces. |
| `input_tokens` | The input tokens of the response. |
| `cache_read_tokens` | The cache-read tokens of the response. |

The payload holds no message, tool or instruction content.
The pieces come from the Pydantic AI request after the `before_model_request` hooks, so they include context pruning and history processors.
A change that only the transport makes, such as the Claude billing block, does not show.
The digests cost one JSON dump and one hash for each piece of each request, so the cost grows with the length of the history.

## Todo

`TodoCapability[Deps](service=service)` has the fixed capability ID `todo` and contributes one instruction and one `todo` tool.
The application injects a `TodoService`; capability construction does not create storage or acquire resources. Results contain the
complete committed state, counts, and active task. See [Todo state and capability](todo.md) for the operation, service, and store
contracts, or [Track phased work with Todo](../guides/use-todos.md) for setup.

The `todo` tool declares `ToolEffect(kind='workspace_write', replay='safe')`.
Each save checks the expected state revision, so a replayed call fails without a change when the state moved on.


## Provider capabilities

Import from `ovid_core.capabilities.integrations`.

`ThinkingEffort = bool | Literal['minimal', 'low', 'medium', 'high', 'xhigh']`.

`ProviderCapability[Deps]` extends `BaseCapability` and requires a `config: ProviderCapabilityConfig`. Its only contributions are the `http` and `https` scheme handlers of a web fetch with the `local` or `auto` strategy. `ProviderCapabilityConfig` is a discriminated union on `kind`:

| Config | Fields and defaults |
| --- | --- |
| `ThinkingCapabilityConfig` | `effort=True`. Accepts `bool`, `minimal`, `low`, `medium`, `high`, or `xhigh`. |
| `WebSearchCapabilityConfig` | `strategy='native'` (`native`, `local`, `auto`), optional `search_context_size`, allowed/blocked domains, positive `max_uses`, and `external_web_access`. `local` always uses the upstream DuckDuckGo search and needs `ovid-core[web-search]`. `auto` uses the provider-run search when the model supports it, and the DuckDuckGo search otherwise. The domain lists, `max_uses`, and `external_web_access=False` need `native`. `local` rejects `search_context_size`. |
| `WebFetchCapabilityConfig` | `strategy='native'` (`native`, `local`, `auto`), optional allowed/blocked domains, positive `max_uses`, `enable_citations`, positive `max_content_tokens`, and `read_tier='ask'` (`ask`, `automatic`). `native` uses only the provider-run fetch. `local` adds no fetch tool. It contributes the `http` and `https` schemes of the `read` tool, which use the upstream local fetch and need `ovid-core[web-fetch]`. `auto` contributes the same schemes, and also gives the provider-run fetch to a model that supports it. The local fetch blocks private, link-local, and cloud metadata addresses on each redirect, and applies the domain lists. `read_tier` sets the approval of web reads, and `automatic` needs `local` or `auto`. `max_uses` needs `native`. `local` rejects `enable_citations` and `max_content_tokens`. For the web reads, see [Read resources](../guides/read-resources.md#web-pages). |
| `ImageGenerationCapabilityConfig` | optional `action` (`generate`, `edit`, `auto`), `output_format`, `quality`, and supported `size`. |
| `XSearchCapabilityConfig` | optional allowed/excluded handles, date range, image/video understanding, and output inclusion. |
| `ToolSearchCapabilityConfig` | optional `strategy` (`keywords`, `bm25`, `regex`) and `max_results=10`. |
| `CodeModeCapabilityConfig` | `tools='read_only'`, `max_tool_calls=100`, `max_duration_seconds=30` and `max_memory_bytes=268435456`. `tools` can also be `'no_approval'`. The three limits must be positive. Adds the `run_code` tool. See [Run tools from code](../guides/code-mode.md). |
| `OpenAICompactionCapabilityConfig` | optional `stateless`, stateful token threshold, stateless message-count threshold, or stateless estimated-token threshold. Mode validation accepts one matching threshold. The estimated threshold uses `estimate_context_tokens`, which counts an image with a fixed cost. |
| `AnthropicCompactionCapabilityConfig` | `token_threshold=150000` with minimum 50000, optional instructions, and `pause_after_compaction=False`. |

The adapter rejects a provider capability that the selected upstream provider does not support.
Web search with the `local` or `auto` strategy is an exception, because it uses a local tool when the provider has no native tool.
Web fetch with the `auto` strategy is also an exception, because the `read` tool reads web pages when the provider has no native fetch.
If the necessary extra is not installed, Ovid Core raises `AgentConstructionError`, and the message names the extra.
Web search raises it at agent construction. Web fetch raises it when the application creates the `ProviderCapability`.

## Agent Skills

Import from `ovid_core.skills`.

`SkillLibraryConfig` requires at least one `directories: tuple[Path, ...]`. Set either `include` or `exclude`, never both. With `missing_directories='skip'`, a run ignores a directory that does not exist. The default is `'error'`. `SkillsCapability[Deps]` is keyword-only, requires `id` and `config`, fixes `description=None`, and defaults to deferred loading.

```python
from pathlib import Path
from ovid_core.skills import SkillLibraryConfig, SkillsCapability

skills = SkillsCapability[None](
    id='project-skills',
    config=SkillLibraryConfig(directories=(Path('.agents/skills'),), missing_directories='skip'),
)
```

The adapter uses the `pydantic-ai-harness` `Skills` capability.
The adapter reads the libraries from the host filesystem.
The agent does not need a Pydantic AI workspace, and the adapter does not attach one to the run.

Library rules:

- List `directories` from highest to lowest precedence.
- When two libraries contain a skill with the same name, the first library supplies the skill.
- A relative directory resolves from the process working directory at agent build.
- The adapter does not expand `~`.
- Skill names must be unique across the `SkillsCapability` values of one agent.

Validation timing:

- `SkillLibraryConfig` validates its fields at construction.
- Agent build does not read the filesystem.
- Each run reads the libraries at run start, so a changed skill applies to the next run.

A run raises `AgentConstructionError` at run start for these conditions:

- A directory does not exist.
- A directory path is a file or a skill package.
- A directory path starts with `~`.
- An `include` or `exclude` name matches no skill.

The `__cause__` attribute of the error contains the upstream error.
A stream emits `RunFailedEvent` and then raises the same error.

A run does not fail for these conditions.
The integration skips the skill and emits a `UserWarning`:

- A lower-precedence library contains a different skill with a name from a higher-precedence library.
- A `SKILL.md` file has invalid frontmatter, an invalid name, or invalid UTF-8.

A skill load records a `CapabilityLoadReturnPart` with the `message` field.
The skill instructions follow in an `OpaqueRequestPart` with `part_kind='instruction-delta'`.

## MCP

Import transport values from `ovid_core.mcp.models`.

### Values and transports

`MCPValues` separates `plain: dict[str, str]` from `credentials: dict[str, CredentialRef]`. The same name cannot appear in both mappings.

- `MCPStdioTransportConfig`: `kind='stdio'`, non-empty `command`, `args=()`, optional `cwd`, and `environment=MCPValues()`.
- `MCPHTTPTransportConfig`: `kind='http'`, validated HTTP `url`, `headers=MCPValues()`, and `oauth=MCPOAuthConfig()`.
- `MCPTransportConfig`: discriminated union of the two.

`MCPHTTPTransportConfig.uses_oauth` is `True` when `headers` has no `Authorization` name. The name check ignores case.

`MCPOAuthConfig` sets the OAuth client of one HTTP server:

| Field | Default |
| --- | --- |
| `client_id` | `None`. Without it, the sign-in registers a client dynamically. |
| `client_secret` | `None`. A `CredentialRef` to the secret of the configured client. |
| `scopes` | `()`. Without scopes, the server metadata selects them. |
| `callback_port` | `None`. Without it, the sign-in binds a random loopback port. |
| `client_name` | `'Ovid'` |

### `MCPServerConfig`

| Field | Default |
| --- | --- |
| `id` | Required non-empty string |
| `transport` | Required `MCPTransportConfig` |
| `include_tools` | `None` |
| `namespace` | `None`. The value must be non-empty when present. |
| `include_instructions` | `True` |
| `exposure` | `'direct'`. One of `'direct'`, `'deferred'`, `'code'` and `'hidden'`. |
| `description` | `None` |

### Configuration construction

Add server definitions to `OvidConfig.mcp_servers`. `AgentFactory` creates the corresponding capabilities and adds them to every built agent.

Pass `credential_resolver` to `AgentFactory` when configured MCP values contain credential references.

Use `create_mcp_capability` directly only for an agent-specific or application-generated server definition.

Import `MCPServerCapability` and `create_mcp_capability` from `ovid_core.mcp.capability`.

```text
async def create_mcp_capability[Deps](
    config: MCPServerConfig,
    *,
    resolver: CredentialResolver | None = None,
    token_store: TokenStore[MCPOAuthRecord] | None = None,
) -> MCPServerCapability[Deps]
```

The factory resolves the referenced environment variables or HTTP headers concurrently.

The factory does not serialize or show the resolved `SecretStr` values. A resolver is optional when there are no credential references.

Missing resolver support raises `CredentialError`.

### Exposure

- `direct`: the server tools reach the model at once.
- `deferred`: the server tools reach the model after `load_capability` loads the server.
- `code`: the server tools are callable only from a `run_code` script. They are not direct tools. Without code mode, the tools are direct tools.
- `hidden`: the agent gets no tools of the server. `inspect_mcp_server` still connects to the server.

A settings value with the removed `defer_loading` field fails validation. The error names `exposure`.

### Unavailable servers

A server that does not start does not stop a run. The run starts without the tools of that server, for each exposure.
The run emits one `CapabilityEvent` with `event='ovid.mcp_server_unavailable'`, `capability_id=<server id>` and `payload={'server_id': <server id>, 'reason': <reason>}`.
The next run tries to connect again.

| `reason` | Cause |
| --- | --- |
| `the connection closed` | The server process ended. |
| `the server did not answer in time` | The server did not complete the MCP handshake in 5 seconds. |
| `the command or its working folder does not exist` | The settings name a wrong `command` or `cwd`. |
| `the command is not executable` | The operating system refused the command. |
| `the connection failed` | The network address does not answer. |
| `the server gave an error at the start` | The server answered with an error, for example an HTTP status 500. |

The reason contains only these fixed words. It never contains a command argument, an environment value, a URL, a header or a text of the server.

When the connection ends during a run, the run continues.
Each later call of a tool of that server gives the model a failed result, for example `MCP server files is not available: the connection closed.`
The resource tools return the same text. `inspect_mcp_server` raises `AgentConstructionError` with the reason.

A child run also continues without the server. The parent stream does not contain this event of a child, so only the parent run reports the server.
An application that must not run without a server has to check for the event.

### OAuth sign-in

An HTTP server with `uses_oauth` gets its tokens from a `TokenStore[MCPOAuthRecord]`.
Pass `mcp_token_stores` to `AgentFactory`. The factory calls it once for each HTTP server that uses OAuth.
Keep one store for each server ID and URL, so two servers with one URL keep separate tokens.

A connection never opens a browser:

- It sends the stored access token.
- It refreshes the token after expiry or after a `401` answer.
- It finishes a started refresh and saves the token also when the run is cancelled. A refresh ends after 30 seconds at the latest.
- After a `401` answer, it reads the store again and uses a token that another process saved.
- When it cannot refresh, it raises `MCPSignInRequiredError`. The message names the server ID and the `/mcp login <id>` step.

A server that needs sign-in does not stop a run. The run starts without the tools of that server.
The run emits one `CapabilityEvent` with `event='ovid.mcp_sign_in_required'`, `capability_id=<server id>` and `payload={'server_id': <server id>}`.

`ovid_core.mcp.sign_in.create_mcp_sign_in_session(config, store, *, resolver)` returns an `AuthenticationFlowSession`:

- `start()` binds the loopback callback and returns a `browser_authorization` interaction with `manual_input='callback_url'`.
- `submit(value)` accepts the redirect URL that the browser shows after the sign-in.
- `poll()` returns `None` until the sign-in ends. Then it returns a `completed` or `failed` interaction.
- `cancel()` stops the sign-in and closes the callback server.

`ovid_core.mcp.sign_in.MCPSignInService(token_stores=..., credential_resolver=...)` keeps one of these sessions for each server ID.
Its methods are `start(server)`, `poll(session_id)`, `submit(session_id, value)`, `cancel(session_id)` and `sign_out(server)`.
`token_stores` has the type of `mcp_token_stores`, so pass the same function to both.
`sign_out` cancels the open session of the server and deletes its tokens.
[`build_mcp_commands`](server.md#command-sets) gives a stdio client these operations.

The MCP SDK does the discovery (RFC 9728 and RFC 8414), the dynamic client registration, PKCE with S256 and the `state` check.
Error text, events and logs of Ovid never contain a token, a code or a verifier.

### Resource tools

`AgentFactory` adds the deferred `MCPResourcesCapability` with the ID `mcp_resources` when at least one configured server is not hidden.

| Tool | Result |
| --- | --- |
| `list_mcp_resources(server, cursor=None)` | `{server, resources, next_cursor}` |
| `list_mcp_resource_templates(server, cursor=None)` | `{server, templates, next_cursor}` |
| `read_mcp_resource(server, uri)` | The text parts. Images and other binary parts reach the model as tool files. |

Each tool uses the open session of the named server. The tools declare the effect `read` with `replay='safe'`.
