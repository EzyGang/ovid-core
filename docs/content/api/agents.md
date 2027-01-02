# Routing and agents

## Routing values

Import from `ovid_core.routing.models`.

### Runtime and capability contracts

```python
class ModelRuntime(Protocol):
    @property
    def model_name(self) -> str: ...
```

`ModelRuntime` is deliberately opaque.
Domain code can identify it but cannot depend on Pydantic AI types.

`ModelCapabilities` contains five required booleans:

- `tools`
- `json_schema_output`
- `json_object_output`
- `image_output`
- `thinking`

It also contains these optional booleans:

| Field | Default | Meaning |
| --- | --- | --- |
| `input_token_counting` | `False` | The model class can count input tokens before a request. |
| `native_web_search` | `False` | The provider runs a web search tool for this model. |
| `native_web_fetch` | `False` | The provider runs a web fetch tool for this model. |
| `image_input` | `True` | The model accepts image input. `ModelConfig.image_input` overrides the profile value. |

`DefaultModelFactory` reads these values from the Pydantic AI model profile.
A fallback route sets each value to `True` only when every candidate model sets it.

Two optional fields name the provider settings that the model takes:

| Field | Values | Meaning |
| --- | --- | --- |
| `prompt_cache` | `'anthropic'`, `'bedrock'`, `'openrouter'`, `'openai'`, or `None` | The prompt cache settings of the model. |
| `native_compaction` | `'anthropic'`, `'openai'`, `'openai_stateless'`, or `None` | The compaction that the provider does. |

`DefaultModelFactory` reads them from the model class and its profile, so a model behind the Pydantic AI Gateway has the same values as the direct model.
`'openai'` needs the Responses API of OpenAI. `'openai_stateless'` is for a model with the setting `openai_store=False`.
A fallback route has a value only when all candidates have the same value.
[Provider settings for a model](extensions.md#provider-settings-for-a-model) shows how to use these values.

`KnownModel(provider, model)` is one catalog entry returned by the default adapter's `get_known_models()`.

### `ModelHandle`

```text
ModelHandle(
    *,
    model_id: str,
    model_name: str,
    capabilities: ModelCapabilities,
    runtime: ModelRuntime,
    context_window: int | None = None,
    resolve: Callable[[], Awaitable[ModelRuntime]] | None = None,
)
```

Public attributes are:

- `model_id`
- `model_name`
- `capabilities`
- `context_window`
- `resolve`

`context_window` contains discovered model metadata when the provider or `genai-prices` supplies it.
The installed `genai-prices` package does not know models that are newer than its release.
To get these models, start `genai_prices.UpdatePrices()` in the application before the first model build, and stop it at shutdown.
While it runs, the build of an unknown model waits up to five seconds for the first update.
Without an update, `context_window` is `None`, and the build does not fail.
Ovid Core does not start this download itself.
The compaction and the pruning of an agent use this window. A window from your own `ModelFactory` therefore needs no second setting.
A fallback route has the smallest window of its candidates.
The read-only `runtime` property exposes the initial model snapshot for adapters.
`repr(handle)` includes only the model ID and name.

The optional `resolve` callback returns the current runtime for the same configured model.
`DefaultAgentCompiler` connects this callback to Pydantic AI `SelectModel`.
Pydantic AI selects the model before each new logical request and manages its lifetime.
Existing requests keep their selected model until they finish.
Static handles use `resolve=None`.

### Selectors

| Selector | Fields | Meaning |
| --- | --- | --- |
| `ModelRef` | `kind='model'`, non-empty `name` | Resolve one configured model or alias. |
| `ModelRouteRef` | `kind='route'`, non-empty `name` | Resolve an ordered configured route. |
| `CandidateModelSelector` | `kind='candidates'`, non-empty `models: tuple[ModelRef, ...]` | Resolve an explicit ordered fallback list. |

`ModelSelector` is the discriminated union of all three selectors.
`AgentModelSelector` in `ovid_core.agents` restricts agent definitions to `ModelRef | ModelRouteRef`.

### `ResolvedModel`

Frozen dataclass returned by the router:

| Field | Meaning |
| --- | --- |
| `handle` | Primary or compiled fallback handle. |
| `provider`, `model` | Provider and model from the first selected configuration. |
| `requested` | Original `ModelSelector`. |
| `selected_model` | Canonical ID of the first selected model. |
| `fallback_order` | Canonical model IDs in attempt order. |
| `explanation` | Human-readable resolution trace. |

## Factory and router

Import `ModelFactory` from `ovid_core.routing.factory`.

```python
class ModelFactory(Protocol):
    async def build(self, *, model_id: str, config: ModelConfig) -> ModelHandle: ...
```

Import `ModelRouter` from `ovid_core.routing.router`.

```python
router = ModelRouter(config=config, factory=model_factory)
resolved = await router.resolve(ModelRef(name='primary'))
```

The router:

1. Resolves canonical model IDs and aliases.
2. Rejects aliases assigned to multiple models at construction.
3. Resolves route entries and explicit candidates in order.
4. Builds each handle once per router.
5. Caches each handle.
6. Compiles multiple handles into a Pydantic AI fallback model.

Unknown model or route names raise `ModelResolutionError`.
The same error tells why the default factory cannot build a model, for example an unknown provider or a package that is not installed.
It never contains the text of an error that can hold a key.
Provider retries finish inside one candidate.
A transient failure is retried on the same candidate up to `ProviderRetryPolicy.max_attempts` times.

The fallback model moves to the next candidate only after an applicable final failure.

## Agent definition

Import from `ovid_core.agents`.

```python
@dataclass(frozen=True, slots=True)
class AgentDefinition[Deps, Output]:
    model: AgentModelSelector
    deps_type: type[Deps]
    output_type: type[Output]
    instructions: tuple[InstructionSource[Deps], ...] = ()
    capabilities: tuple[BaseCapability[Deps], ...] = ()
    toolsets: tuple[BaseToolset[Deps], ...] = ()
    tools: tuple[BaseTool[Deps, Any, Any], ...] = ()
    tool_approval: ToolApproval | None = None
    hooks: tuple[BaseToolHook[Deps], ...] = ()
    permissions: PermissionPolicy | None = None
    policy: AgentRunPolicy = AgentRunPolicy()
    observability: ObservabilityConfig = ObservabilityConfig()
    services: AgentServices = AgentServices()
    resource_schemes: tuple[SchemeHandler, ...] = ()
    content_formats: tuple[FormatHandler, ...] = ()
    resource_prefer: Mapping[str, str] = field(default_factory=dict)
    redactor: SecretRedactor | None = None
```

`tools` adds single tools to the agent. A tool that belongs to instructions, hooks or services goes into a capability.

`resource_schemes`, `content_formats` and `resource_prefer` configure the `read` tool of a `ReadCapability`, as [Read resources](../guides/read-resources.md) describes.

The definition contains all immutable construction input.

`instructions` accepts static strings and dynamic `InstructionSource` callables, as [Capability contracts](extensions.md#capability-contracts) describes.
The adapter evaluates each callable source before each model request.

Capabilities can add these values:

- Instructions
- Tools
- Toolsets
- Hooks
- Model settings

The compiler also adds direct toolsets and the agent hooks.
The agent hooks apply to every tool, and capability hooks apply only to the tools of their capability.
A capability can also contribute agent hooks with `CapabilityContributions.agent_hooks`. These hooks apply to every tool, as the hooks of `AgentDefinition.hooks` do.
[Tool hooks](extensions.md#tool-hooks) describes the rules.

### Ovid tool approval

The `tool_approval` value overrides the approval value on every Ovid `BaseTool` in the agent.
The default value, `None`, keeps the value from each tool.
A tool that requires approval pauses the run before the tool runs.
[Deferred runs](#deferred-runs) shows how to answer the pause.

Use this value to let the application run all Ovid tools without an approval pause:

```python
AgentDefinition[AppDeps, Answer](
    model=ModelRef(name='primary'),
    deps_type=AppDeps,
    output_type=Answer,
    capabilities=(WorkspaceFilesCapability(),),
    tool_approval=ToolApproval(required=False),
)
```

The proxy advertises these tools as normal Pydantic AI function tools.
These controls still apply:

- Workspace policy
- Path validation
- Observations
- Timeouts
- Cancellation

Set `required=True` to require approval for all Ovid tools.
This override does not change tools from a Pydantic AI capability passthrough.
Those tools keep the approval behavior of their source capability.

### Permission policy

Set `permissions` to let a `PermissionPolicy` decide over each tool call, with approval modes, rules and restricted folders.
The policy also decides over MCP tools and tools from a passthrough, and it decides after all hooks.
A `ToolApproval(required=True)` then asks only when neither a rule nor the mode allows the call.
`None` is the default. Then only the `ToolApproval` of each tool, the hooks and the tools themselves ask.
[Control permissions](../guides/control-permissions.md) describes the policy.

### Secret redaction

Set `redactor` to replace known secret values in the texts that leave the agent.
Import `SecretRedactor` from `ovid_core.redaction`.

```python
from ovid_core.redaction import SecretRedactor

redactor = SecretRedactor((('deploy key', 'example-value-1234'),))

assert redactor.redact('Use example-value-1234.') == 'Use [secret: deploy key].'
```

Each pair has a name and a value.
The label contains the name.
A longer value is replaced before a shorter value that is a part of it.
A value with less than 8 characters is ignored, because it matches ordinary text too often.
The redactor also finds a value with JSON escapes, and each line with 16 or more characters of a value with many lines, such as a PEM key.

`update(values)` adds more pairs at any time, for example after a token refresh.
All agents with the same `SecretRedactor` object use the new values at once.

`SecretRedactor.from_environment(environment, extra_names=...)` knows the values of `SECRET_VARIABLES`, which are the keys of the model providers, and of your own variables:

```python
import os

from ovid_core.redaction import SecretRedactor

redactor = SecretRedactor.from_environment(os.environ, extra_names=('DEPLOY_KEY',))
```

A name without a value is not an error.

The redactor changes these texts:

| Text | Rule |
| --- | --- |
| Tool results | Content, metadata, and object keys, for the model, the events, and the history. This includes MCP tools and passthrough Pydantic AI tools. |
| Tool errors | Every error text of a tool, before a limit cuts it |
| Output limits | The preview and the artifact contain only redacted text |
| Events | `report_progress`, `emit`, `enqueue`, and the arguments of a tool call |
| `run_code` | The result, the errors, and the call records of a script |
| Child runs | The prompt in the events, the output, the reports, and the records |
| Text and thinking in a stream | Also when two deltas split a value |
| Final output | A `str` output, and the messages in a server response |
| Conversation tree | The previews |

These texts keep the secret:

- The model gets its own earlier text and arguments without a change, and the stored history keeps them.
- A tool runs with the exact arguments.
- A `DeferredToolRequest` and a `ToolDeferredEvent` show the exact arguments, because the user approves these arguments.
- User prompts and compaction requests do not change.
- An output with a type other than `str` does not change.
- Logs, telemetry, and the `__cause__` of an exception do not change.

A stream holds the end of a text when the end can be the start of a secret.
The held text arrives with the next delta, or when the text ends.

Use these methods for a text that your application shows itself:

| Method | Function |
| --- | --- |
| `redact(text)` | Replaces the values in a text |
| `redact_json(value)` | Replaces the values in each string and each object key |
| `redact_cut(text, start=False, end=False)` | Also replaces a part of a value, of 6 or more characters, at an edge that a limit cut |
| `find_label(text)` | Returns the first label in the text that stands for a value of this redactor, or `None` |
| `redact_file(path)` | Replaces the values in a UTF-8 file. Only the owner can read the new file. |

`StreamRedactor(redactor)` redacts a text that arrives in pieces.
`feed(text)` returns the redacted text that is safe to show, and `flush()` returns the held end.
`redact_message(message, redactor)` from `ovid_core.messages.redaction` returns a copy of an `AgentMessage` for a display.

The model sees the label and not the value, so a text that it writes can contain the label.
Before a tool of yours writes such a text over a file, use `find_label` to refuse a label that the file does not contain already.
Otherwise the file loses the value. The file tools of Ovid Native do this check.

Redact a text before you cut it.
A cut can leave a part of a secret that no search finds.

## Compiler and runtime protocols

```python
class AgentCompiler(Protocol):
    def compile[Deps, Output](
        self,
        definition: AgentDefinition[Deps, Output],
        resolved: ResolvedModel,
    ) -> AgentRuntime[Deps, Output]: ...
```

`AgentRuntime[Deps, Output]` supplies:

```text
async def run(
    prompt: str | Sequence[UserContent] | None,
    *,
    resume: DeferredToolResume | InterruptedRunResume | None,
    deps: Deps,
    messages: tuple[AgentMessage, ...],
    run_id: RunId | None,
    conversation_id: ConversationId | None,
    usage_tracker: UsageTracker | None,
    entries: tuple[AppEntryPart, ...],
) -> RunResult[Output] | DeferredRunResult

def stream(
    prompt: str | Sequence[UserContent] | None,
    *,
    resume: DeferredToolResume | InterruptedRunResume | None,
    deps: Deps,
    messages: tuple[AgentMessage, ...],
    run_id: RunId | None,
    conversation_id: ConversationId | None,
    usage_tracker: UsageTracker | None,
    journal: RunJournal | None,
    entries: tuple[AppEntryPart, ...],
    pending: PendingContent | None,
) -> AbstractAsyncContextManager[AgentStream[Output]]

async def compact(
    messages: tuple[AgentMessage, ...],
    *,
    instructions: str | None,
) -> CompactionResult
```

`OvidAgent.compact` calls `compact` of the runtime. [Compaction](compaction.md) describes it.

`AgentStream[Output]` is an `AsyncIterator[AgentEvent]` with these members:

- A `result: RunResult[Output] | DeferredRunResult` property.
  The result becomes available after complete consumption inside the context manager.
- A `get_partial() -> PartialRunResult | None` method.
  It returns the transcript of a run that ended with an error or a cancellation.
- A `steer(content: str | Sequence[UserContent]) -> str` method.
  It sends the content to the next model request of the run.
- A `follow_up(content: str | Sequence[UserContent]) -> str` method.
  It sends the content when the model would end the run, so the model gets one more turn.

`get_partial()` returns `None` while the run continues, after a completed or deferred run, and after a failure before the run added a message.
The stream sets the partial before it raises the normalized error out of the context manager.
Read it after the `async with` block:

```python
from ovid_core import AgentRunError

try:
    async with agent.stream('Fix the tests.', deps=deps) as events:
        async for event in events:
            render(event)
except AgentRunError:
    partial = events.get_partial()
    if partial is not None:
        await store.append(partial.conversation_id, partial.messages)
    raise
```

[`PartialRunResult`](runtime.md#partialrunresult) describes the fields and the boundary message.
The Ovid servers commit the partial for you, as [Persistence on failure](server.md#persistence-on-failure) describes.

A custom `AgentRuntime` must accept both prompt types and the `resume` value.
It must raise `AgentRunInputError` when `prompt` and `resume` are both `None`.
It must also raise `AgentRunInputError` for a prompt together with `InterruptedRunResume`.
A custom `AgentStream` that keeps no partial transcript returns `None` from `get_partial()`.
A runtime that passes its keywords on can type them with `Unpack[RunOptions[Deps]]` and `Unpack[StreamOptions[Deps]]` from `ovid_core.agent_runtime`.

`stream` also takes `journal`, a `RunJournal` from `ovid_core.persistence`.
`OvidAgent.stream` accepts `journal=None` as the default and passes the value to its runtime.
`PydanticAIAgentRuntime` adds the transcript journal capability to a run that has a journal.
A custom `AgentRuntime` that wraps another `OvidAgent` must pass `journal` to it.
The Ovid servers create the journal, as [Journaled runs](server.md#journaled-runs) describes:

```python
from ovid_core.persistence import RunJournal

journal = RunJournal(store=store, conversation_id=conversation_id)
async with agent.stream('Fix the tests.', deps=deps, conversation_id=conversation_id, journal=journal) as events:
    async for event in events:
        render(event)
```

`journal.messages` holds the run messages that the step commits stored.
`await journal.end(outcome)` appends the `RunEndedEntry` of the run. It does nothing when the run wrote no entry.

### Steering and follow-ups

`steer` and `follow_up` add user content to a run that is active.
Both methods are safe to call from another task or from another thread.
Each method returns an `enqueue_id`.
The stream emits a `MessagesEnqueuedEvent` with the same `enqueue_id` when the content enters the run history.

- `steer` content goes into the next model request, also during a tool call.
- `follow_up` content waits until the model would end the run, after all `steer` content.
- Content that arrives before the run starts goes into the first model request, after the prompt.
- The run starts at the first iteration. Content steered on a stream that the caller never iterates is not delivered.
- A call after the run ended raises `RunNotActiveError`. The application keeps such content itself.
- A call with an empty content sequence raises `AgentRunInputError`.

```python
async with agent.stream('Fix the tests.', deps=deps) as events:
    async for event in events:
        if user_typed_a_correction():
            events.steer('Use the v2 API.')
        render(event)
```

`OvidAgent.stream(..., pending=PendingContent(items=...))` takes content that arrived after an earlier run of the conversation ended.
The first model request carries each item as a user prompt part before the prompt, and the journal records it in that request.
The runtime sets `PendingContent.sent` to `True` after the journal records that request and before the model call.
A run that ends before that point leaves `sent=False`, so the caller still holds the content for a later run.
The Ovid servers use it for [late steering content](server.md#steering).

### App entries

An `AppEntryPart` keeps application state in the history, and the model never receives it.
`OvidAgent.run(..., entries=...)` and `OvidAgent.stream(..., entries=...)` add one request message with the entries.
That message starts `RunResult.messages`, after the closing request of interrupted calls, and the journal records it in the first step.
Later runs keep the message in `RunResult.history` and leave it out of each model request.
A history processor or a compaction that replaces the model messages keeps the app entries in `RunResult.history`.
The app entries of the replaced messages go directly before the first compaction part of the replacement, or after the replacement when it has no compaction part.

```python
from ovid_core.messages import AppEntryPart

result = await agent.run('Fix the tests.', deps=deps, entries=(AppEntryPart(entry_type='bookmark', data={'line': 3}),))
```

### Deferred runs

A run pauses when a tool call waits for the application.
These conditions pause a run:

- The model calls a tool that requires approval.
- A tool raises `ToolApprovalRequired`.
- A tool raises `ToolDeferred`.

A paused run returns `DeferredRunResult` instead of `RunResult[Output]`.
`DeferredRunResult.requests` lists every pending call.
[Results](runtime.md#results) describes the two result models.

To continue the run, build the resume input from the requests and pass it with the paused history:

```python
from ovid_core.runtime import DeferredRunResult
from ovid_core.tools import ToolCallApproved, ToolCallDenied

result = await agent.run('Delete the old notes.', deps=deps)
if isinstance(result, DeferredRunResult):
    answers = {
        call.tool_call_id: ToolCallApproved() if user_approves(call) else ToolCallDenied(message='Not now.')
        for call in result.requests.calls
    }
    result = await agent.run(
        resume=result.requests.resume(answers),
        deps=deps,
        messages=result.history,
    )
```

`DeferredToolRequests.resume` checks the answers before any model call.
It raises `DeferredToolAnswerError` when an answer is missing, names an unknown call, or has the wrong kind.
Every pending call needs an answer in the same resume.
A resume can also contain a new prompt.
The model then receives the prompt after the tool results.

A run with neither a prompt nor resume input raises `AgentRunInputError` before any model call.

A new prompt without resume input closes each pending call in `messages`.
Each call gets a tool result with outcome `interrupted`, and the tool does not run.
The model receives these results before the new prompt.
The first message of `RunResult.messages` is a request with these results.
Thus a store that receives only `messages` also keeps them.
This rule applies when the history ends on the paused response and when it ends on a request with results of other calls.
A resume does not close the pending calls.

### Interrupted runs

A run that failed, was cancelled, or stopped with its process has no pending calls to answer.
To continue that run, pass `InterruptedRunResume` from `ovid_core.tools` with the stored history and no prompt:

```python
from ovid_core.tools import InterruptedRunResume

result = await agent.run(resume=InterruptedRunResume(), deps=deps, messages=history)
```

The run adds no `UserPromptPart`.
`PydanticAIAgentRuntime` prepares the history before the run:

1. It removes one trailing boundary response of a partial transcript.
   It identifies the boundary by its fields: role `response`, `provider_name='ovid'`, `finish_reason='error'`, and `state='interrupted'`.
2. When the last response has calls without a result, the history ends at that response.
   The run then executes the calls of that response again.
3. When the last message is a request, the run sends that request to the model again.

Pydantic AI treats a final text response as the run output.
Thus the runtime removes the boundary, and the model does not receive the boundary text.
A store that commits the result history no longer has the boundary, but the journal keeps the outcome of the earlier run.

Each call of the last response gets one of these results:

- A call with an answer in a later request never runs again. It gets the stored answer back, as the table below shows.
- A call without an answer runs again when the `ToolEffect` of its current tool has `replay='safe'`.
- Another call without an answer returns the recovery text with an UNKNOWN effect, and the tool does not run.

| Stored answer | Answer in the resumed run |
| --- | --- |
| Success result without file content | The same content and metadata |
| Retry, as a `RetryPromptPart` or a `retried` result with text content | The same retry text |
| `failed` or `denied` result with text content and no metadata | The same outcome and text |
| Another answer, for example an `interrupted` result | A success result with the UNKNOWN recovery text |

Pydantic AI cannot give a call that does not run the outcome `interrupted`, file content, or metadata on a result that is not a success.
Thus the runtime replaces such an answer with the UNKNOWN text.
When the stored answer already starts with this text, the runtime keeps the complete answer, because it can list the calls of a `run_code` script.

The runtime reads the current effect with `resolve_effect`, as [Declaring tool effects](extensions.md#declaring-tool-effects) describes.
These rules apply only to the calls of the last response, not to new calls in the resumed run.

The runtime raises `NothingToResumeError` before any model call in these conditions:

- The history is empty.
- After the boundary removal, the history ends with a response that has no call without a result.

[Resume](server.md#resume) describes the server request, the journal checks, and the restart limit.

### Prompt types

`OvidAgent.run` and `OvidAgent.stream` accept the same `prompt` types as the runtime.
A prompt is a string or a sequence of `UserContent` items from `ovid_core.messages`.
Use a sequence to send text with images, audio, video, or documents.

```python
import base64

from ovid_core.messages import BinaryContent, ImageUrl, TextContent

result = await agent.run(
    (
        TextContent(content='Compare these images.'),
        ImageUrl(url='https://example.com/chart.png'),
        BinaryContent(data=base64.b64encode(image_bytes), media_type='image/png'),
    ),
    deps=deps,
)
```

The run history holds the prompt as a `UserPromptPart` with the same items.
The selected model must accept each media type.
[User content items](runtime.md#user-content-items) lists each item and its fields.

## Constructing and running agents

```python
factory = AgentFactory(
    config=config,
    model_factory=None,
    compiler=None,
    provider_api_key=None,
    credential_resolver=None,
    capability_types=(),
    resource_schemes=(),
    content_formats=(),
)
agent = await factory.build(definition, model=None)
```

The factory supplies these defaults when their arguments are absent:

- `DefaultModelFactory`
- `ModelRouter`
- `DefaultAgentCompiler`

The factory converts `config.mcp_servers` and `config.capabilities` to capabilities.
`credential_resolver` resolves credential references inside MCP environment variables, MCP headers, and capability spec arguments.
`capability_types` adds plugin and application capability types to the spec type registry.
For the spec rules, see [Capabilities from configuration](extensions.md#capabilities-from-configuration).
`resource_schemes` and `content_formats` add resource handlers to every agent that the factory prepares, for example the handlers from `PluginHost`.

The optional `model` argument overrides the definition model for the constructed agent.

Applications that construct prompts from the effective extension surface can split preparation from compilation:

```python
prepared = await factory.prepare(definition, model=None)
extension_context = prepared.context
prepared = prepared.with_instructions((*definition.instructions, render_extensions(extension_context)))
agent = factory.build_prepared(prepared)
```

`prepare` returns a frozen `PreparedAgentDefinition` with the bound definition and an `AgentBuildContext`.
Preparation performs these actions:

- Resolves the model
- Constructs configured capabilities
- Validates service requirements
- Binds each capability once

The context describes these values:

- Selected model and its `context_window`, `input_token_counting`, `native_web_search`, `native_web_fetch`, `image_input`, `prompt_cache`, and `native_compaction` values
- Capabilities
- Static Ovid tools
- Dynamic Ovid toolsets
- Bound services
- The names of the resource schemes and the IDs of the content formats that the agent can read

Tool descriptors include these fields:

- Effective wire name
- Description
- Argument JSON Schema
- Approval policy
- Effect (`ToolEffect`)
- Timeout
- Input format
- Deferred-loading state

Dynamic toolset descriptors expose identity and ownership because their concrete tools can change between model steps.
Each bound component produces its own descriptor:

- `BaseCapability`
- `BaseTool`
- `BaseToolset`

`with_instructions(instructions: tuple[InstructionSource[Deps], ...])` replaces only the prepared definition instructions.
`build_prepared` compiles the prepared definition.
It does not repeat these actions:

- Capability construction
- Service binding
- Model resolution

`extend_prepared(prepared, capabilities)` adds capabilities to a prepared definition, for example a capability that the context of the model decides.
`mount_read_tool(prepared)` adds the `read` tool when a handler can serve it, as [Read resources](../guides/read-resources.md#mount-the-read-tool) describes.
`build` calls `prepare` followed by `build_prepared`.

`OvidAgent.run` and `OvidAgent.stream` accept the same optional override:

```python
result = await agent.run(
    prompt,
    deps=deps,
    model=ModelRef(name='user-selection'),
)
```

The override applies only to that run or stream.
The router builds each configured model handle once.
Its resolver can replace the underlying model when credentials change.

The public `diagnostics` value describes the model selected when the factory built the agent.
A run override does not mutate this value.

### Agent for one small task

Some tasks need one request to a model of their own, for example a title, a summary, or the description of an image.
`build_text_agent` builds an agent without dependencies that returns text:

```python
from ovid_core.config import ModelConfig
from ovid_core.policy import AgentRunPolicy, AgentUsageLimits
from ovid_core.text_agent import build_text_agent

agent = await build_text_agent(
    'title',
    model=ModelConfig(provider='openai', model='gpt-6-luna', settings={'max_tokens': 200}),
    instructions='Write a title of at most seven words for the text.',
    model_factory=model_factory,
    policy=AgentRunPolicy(limits=AgentUsageLimits(requests=1), timeout_seconds=60),
)
result = await agent.run('The meeting moves from Monday to Friday.', deps=None)
```

The name is the model ID that the model factory and the errors get.
`capabilities`, `observability` and `redactor` are optional and have the meaning of the `AgentDefinition` fields.
Without `model_factory`, the function uses the default model factory.

### Agent that follows a configuration

Import from `ovid_core.rebuilding`.

`create_rebuilding_agent(rules)` returns a `RebuildingAgent`.
Its `agent` loads the configuration before each run and builds a new agent when the configuration changed.
`agent` stays the same object, so a server registers it one time.
[Rebuild an agent after a change](../guides/embed-agents.md#rebuild-an-agent-after-a-change) contains an example.

`RebuildRules` has these fields:

| Field | Value |
| --- | --- |
| `load` | An async function that returns the present configuration. |
| `build` | An async function that builds an `AgentBuild` for a configuration. |
| `is_same` | A function that compares two configurations. The default is `==`. |
| `background` | The `BackgroundChildRuns` of the application, or `None`. The default is `None`. |
| `get_stop_reason` | A function that gets the old and the new configuration. It returns why the background children of the old build must stop, or `None`. By default, they continue. |
| `create_change_error` | A function that creates the error for a configuration that changed during each of three builds. The default is `AgentRebuildError`. |
| `close_timeout_seconds` | The time limit of `RebuildingAgent.close` for the builds. The default is `10`. |

`AgentBuild` is a frozen dataclass with `configuration`, `agent`, `close` and `child_profiles`.
Make a subclass to keep more values of a build, for example a status.

These rules apply:

- A run keeps its build until it ends. A change applies to the next run, which starts at once, also inside a tool of an active run.
- Two builds can be open at the same time. `build` can run while an earlier build has active runs, so it must not change or take over what these runs use.
- A failed `load` or `build` fails the run. The agent never uses the old build after a change.
- A configuration that changes during a build starts another build.
- A replaced build closes when its runs and its background children end. `child_profiles` tells which children belong to it.
- `get_current_build()` returns the newest build. Without an active run of that build, it first applies a change of the configuration.
- `close()` refuses new runs, waits for the active runs and then closes all builds. Stop the background children first.

## Construction diagnostics

Import diagnostic models from `ovid_core.agent_build` or the high-level `ovid_core` package.

`AgentConstructionDiagnostics` fields:

- `provider`, `model`: selected provider pair.
- `requested`: original agent selector.
- `selected_model`: canonical primary model ID.
- `fallback_order`: canonical attempt order.
- `context_window`: discovered maximum context tokens, or `None` when metadata is unavailable.
- `policy`, `observability`, `tool_approval`: effective definition values.
- `extensions`: ordered `AgentExtensionProvenance` entries.
- `services`: one `AgentServiceDiagnostic` for each bound service.

Each provenance entry contains these values:

- A `kind` identifying the component type
- A non-empty `id`
- A non-empty `source`

The supported component types are:

- `capability`
- `tool`
- `toolset`
- `hook`
- `instructions`

Diagnostics contain configuration and source names.
They do not contain credentials or upstream runtime objects.
