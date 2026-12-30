# Pydantic AI adapters

Third-party runtime objects live under `ovid_core.adapters`.
Domain code should depend on Ovid-owned values.
Applications should use these APIs only at composition boundaries.

## Model construction

Import from `ovid_core.adapters.pydantic_ai.models`.

### `DefaultModelFactory`

`DefaultModelFactory` implements `ModelFactory`:

```python
factory = DefaultModelFactory(provider_api_key=None)
handle = await factory.build(model_id=model_id, config=model_config)
```

The factory passes `provider:model` to upstream model inference.
The built-in test model maps to `test`.

For the `anthropic` provider, the factory builds an Anthropic model that keeps the boundary of a server-side fallback.
The model uses the same provider, settings and profile as upstream model inference.
In a server-side fallback, a `fallback` block marks where one model stops and the next model continues in the same response.
After the final `fallback` block, the model changes the response as follows:

- It removes the thinking parts and the tool call parts from before the block. Anthropic rejects these parts in the next request.
- It keeps the text parts.
- It sets `model_name` to the model after the block.
- It sets `provider_details['fallback']` to the `from`, `to` and `trigger` values of the block.

A non-streamed response does not include the `fallback` block in its parts.
The Claude subscription factory uses the same model.

The factory:

- merges model settings
- applies model concurrency
- normalizes capabilities
- returns an opaque handle

The factory resolves `provider_api_key` during construction.
The agent compiler uses Pydantic AI `SelectModel` to resolve it before each new logical model request.
When the key changes, the factory builds a replacement model.
Active requests keep their original provider until they finish.
The factory reuses the current model when the key does not change.

Pydantic AI manages model lifetimes.
Credential versions share the configured concurrency limiter.

The factory preserves `CredentialError` exceptions.
When the key is `None`, the Pydantic AI provider reads its own environment variables.
If the provider then raises `UserError`, the factory raises `CredentialError` with the Pydantic AI message and no cause.
It converts other construction failures to `ModelResolutionError`.
Each converted `ModelResolutionError` omits the original message and cause.

Gateway-prefixed providers use the upstream gateway factory, so the application key remains scoped to the gateway endpoint.

### `get_known_models`

```text
def get_known_models() -> tuple[KnownModel, ...]
```

`get_known_models()` delegates to the Pydantic AI model catalog.
It divides each identifier into a typed provider and model pair.

The catalog gives information only.
An unknown future pair remains valid until model construction cannot resolve it.

### `get_available_api_key_models`

```text
def get_available_api_key_models() -> tuple[KnownModel, ...]
```

`get_available_api_key_models()` returns the models that an agent can use with an API key.
The provider adapter must be installed and accept an explicit `api_key` argument.

The list has two sources:

- the Pydantic AI model catalog
- the models of the `genai-prices` list that continue a model line of the catalog with a higher version

For example, `claude-opus-5-6` continues the line of `claude-opus-5-5`.
A model of a new line is not in the list until the Pydantic AI catalog contains the line.
The list leaves out decision models and each model whose Pydantic AI profile does not support tools, such as an image model.

The function reads the price list from memory, so it needs no network connection and no API key.
Without a price update, it uses the price list of the installed `genai-prices` package.
To get newer models, run `genai_prices.UpdatePrices()` in the application.

`get_available_api_key_model_options()` returns the same models as grouped `ModelSelectionOptions`.

Both functions leave out a provider whose installed package does not load, and log a warning with the type of the error.

Availability does not validate remote credentials or model access.
Provider-specific environment requirements still apply, including AWS region configuration for Bedrock and Bedrock Mantle.

## Agent compilation

`DefaultAgentCompiler.compile(definition, resolved)` implements `AgentCompiler`.
It returns an Ovid `AgentRuntime`.

Compilation maps:

- types
- instructions
- retries
- extensions
- policy
- concurrency
- observability

Invalid runtime values or construction failures raise `AgentConstructionError`.

The compiler adds a subclass of the Pydantic AI `RetryOnModelErrors` capability to each agent.
The capability uses the values of `AgentDefinition.policy.provider_retry` and the default Pydantic AI transient error types.
It sets the provider SDK retry count to `0` for each request, so that only one retry layer runs.
The Codex subscription client also has an SDK retry count of `0`.
For a route, the compiler gives the first candidate to the agent and adds the Pydantic AI `ModelFallback` capability with the other candidates.
Each candidate gets `max_attempts` attempts of its own.
The request moves to the next candidate only after the retries of the current candidate end, or at once after an eligible failure that is not transient.

The subclass emits a `ProviderRetryEvent` before each wait.
Pydantic AI keeps the attempt number and the wait in private members, and it waits in the private `_retry_later` method.
The subclass reads `_attempt`, replaces `_delay` for the overload backoff, and replaces `_retry_later`.
A test checks the exact events, so a change to these private members fails the test suite.
`RetryOnModelErrors.for_run` copies the capability for each run, so concurrent runs do not share the attempt count or the stored hook context.

Pydantic AI yields an event that a hook emits during a model request only after the request ends.
Thus the retry event is an immediately dispatched `CapabilityEvent`.
Each streamed run adds a listener capability that puts the event in a queue.
The Ovid stream reads this queue and the Pydantic AI event stream at the same time.
It ignores the later copy of the event in the Pydantic AI event stream.
A non-streamed run has no listener, because a listener makes Pydantic AI stream each model request.

The recovery cycles of `ProviderRetryPolicy.recovery_delays_seconds` run where the error that ends the run occurs.
Pydantic AI runs the error hook of `RetryOnModelErrors` before the hook of `ModelFallback`.
Thus on a route, the `ModelFallback` subclass raises the final error, and the retry subclass never sees it.
For a route, the `ModelFallback` subclass runs the cycles as Pydantic AI fallback passes.
It replaces the private `_waiting_may_help` and `_pass_delay` methods.
The first attempt of a pass resets the attempt count of the retry subclass.
For a single model, the retry subclass runs the cycles after its last attempt fails.
It then clears the private `_model` member, so that the next attempt starts a new attempt count.

The compiler also adds the prompt prefix change log to each agent.
It emits `ovid.prompt_prefix_changed` when a request does not extend the previous request of the same conversation and model.
See [Prompt prefix change log](extensions.md#prompt-prefix-change-log).
The log reads the deferred tool visibility of each model class through the private Pydantic AI method `_tools_resolved_for_messages`.
A test checks the `tools` piece after a capability load, so a change to this method fails the test suite.

The compiler also adds the output limit recovery to each agent.
See [Recovery after the output token limit](errors.md#recovery-after-the-output-token-limit).
Its `after_node_run` hook replaces the `CallToolsNode` of a thinking-only response at the output token limit with a `ModelRequestNode` for the follow-up request.
Thus the follow-up request does not use the output retry budget of the agent.
Its `before_model_request` hook lowers the `thinking` setting of the follow-up request.
Its `prepare_model_request` hook removes the stopped responses from each request, after the last hook that can write the request messages to the history.
The compiler puts it before the compaction capabilities, so that the usage of a stopped response does not start a compaction.

## Extension adaptation

Import from `ovid_core.adapters.pydantic_ai.extensions`.

- `PydanticAIExtensions[Deps]` is a frozen dataclass containing adapted `capabilities` and `toolsets`.
- `adapt_agent_extensions(capabilities, toolsets, tool_approval=None, retries=AgentRetryPolicy())` returns the adapter bundle.

`adapt_agent_extensions`:

- validates IDs
- adapts provider integrations
- adapts skills integrations
- adapts MCP integrations
- combines capability and direct toolsets

Import from `ovid_core.adapters.pydantic_ai.tools`:

- `PydanticAIToolsetAdapter(source=..., tool_approval=None, capability_id=None, deferred_capability_id=None, retries=AgentRetryPolicy())` adapts a `BaseToolset` to Pydantic AI lifecycle and execution.
  `capability_id` names the capability that owns the tools.
  `deferred_capability_id` names the deferred capability that owns the tools.
  For each tool call, the adapter gives the tool a `ToolEventSink` that emits through Pydantic AI `RunContext.emit`.
  The sink emits a Pydantic AI `CapabilityEvent` when `ctx.capabilities` contains `deferred_capability_id`, and a `CustomEvent` in all other cases.
  A tool event has `capability_id` as its `capability_id`, so a tool from `AgentDefinition.toolsets` has `None`.
  `get_listed_tool(name)` returns the Ovid tool of the latest listing with that wire name, or `None`.
- `PydanticAICapabilityAdapter(source)` adapts the instructions and model settings of an Ovid capability.
  It keeps static instruction strings and wraps each dynamic source in a Pydantic AI instruction function or model-settings callable that receives the Ovid `RunContext`.
  `adapt_agent_extensions` adapts the tools and toolsets of the capability.

Each Ovid tool definition has `metadata['ovid_approval']` and `metadata['ovid_effect']` as JSON.
An Ovid tool from a capability also has the capability ID in `metadata['ovid_capability_id']`.
Import `resolve_effect(tool_def)` from `ovid_core.adapters.pydantic_ai.effects` or `ovid_core.adapters.pydantic_ai`.
It returns the `ToolEffect` of an Ovid tool, an MCP tool, or another Pydantic AI tool.
[Declaring tool effects](extensions.md#declaring-tool-effects) gives the rules.

`retries` supplies the tool retry budget, the tool failure mode, and the maximum failure text length to each adapted Ovid tool.
`DefaultAgentCompiler` passes `AgentDefinition.policy.retries`.
The adapter passes a Pydantic AI `ApprovalRequired` or `CallDeferred` exception from a tool to Pydantic AI unchanged in both failure modes.
It converts `ToolApprovalRequired` to `ApprovalRequired` and `ToolDeferred` to `CallDeferred`, with the same metadata and kind.
In `'return'` mode, the adapter also passes a Pydantic AI `ModelRetry` or `ToolFailed` exception unchanged.
In `'raise'` mode, the adapter wraps these two exceptions in `ToolExecutionError`.

`PydanticAIAgentRuntime` adds `DeferredToolRequests` to the output types of each run, not to the compiled agent.
`upstream_agent.output_type` stays the definition output type.
The runtime converts resume input to Pydantic AI `DeferredToolResults`:

| Ovid answer | Pydantic AI value |
| --- | --- |
| `ToolCallApproved()` | `ToolApproved()` in `approvals` |
| `ToolCallDenied(message)` | `ToolDenied(message)` in `approvals` |
| `ToolCallReturned(value)` | `value` in `calls` |
| `ToolCallFailed(message)` | `ToolFailed(message)` in `calls` |

For a run with a prompt and no resume input, the runtime closes each pending call of the last response as `interrupted`.
It adds one request with a tool result for each call, with the Pydantic AI text `INTERRUPTED_TOOL_RETURN_CONTENT`.
The request has no run ID, because Pydantic AI rejects a history that contains the ID of the current run.
The request is the first message of `result.messages`, and `result.history` is the input history followed by `result.messages`.

For `InterruptedRunResume`, the runtime gives no `DeferredToolResults` and passes `user_prompt=None` to Pydantic AI.
It also adds a capability whose `wrap_tool_execute` checks each call of the last response before the tool runs.
A call with a stored answer never runs again.
The capability gives back a success result as `SkipToolExecution(ToolReturn(...))` with its metadata.
It raises `ModelRetry` for a retry, and `ToolFailed` for a failed result.
It gives back a denied result as `SkipToolExecution(ToolDenied(...))`.
An open call that must not run raises `SkipToolExecution` with the UNKNOWN recovery text.
The capability returns `CapabilityOrdering(wraps=(OvidToolHooksCapability,))` from `get_ordering`.
Thus Pydantic AI places it outside the tool hooks capability, and only a call that runs reaches the hooks.
[Interrupted runs](agents.md#interrupted-runs) describes the rules.

Import `adapt_integration_capability` from `ovid_core.adapters.pydantic_ai.integrations`.

`adapt_integration_capability` adapts these capability types:

- `ProviderCapability`
- `SkillsCapability`
- `MCPServerCapability`

It returns `None` for other capability types.

During execution, the adapter:

- validates argument and result models
- applies approval policy
- applies timeouts
- maps `ToolResult` to a Pydantic AI `ToolReturn`: `content` and `files` go to the model, and `metadata` stays out of band
- preserves cancellation

Duplicate tool or extension IDs raise `ExtensionCollisionError`.
A duplicate tool ID or toolset ID names both owners, for example `Duplicate tool ID 'add' from capability 'jira.math' and capability 'wiki.math'`.
A toolset that the agent definition adds directly is named `toolset '<id>'`.
`DefaultAgentCompiler` also adds a capability that checks the tool names of the whole agent toolset when Pydantic AI lists
the tools for a model step. A tool name that two toolsets share raises `ExtensionCollisionError`. This check includes the
tools of [Pydantic AI capability passthrough](extensions.md#pydantic-ai-capability-passthrough).

## Tool hooks capability

`DefaultAgentCompiler` adds one agent capability that runs the Ovid tool hooks.
It receives `AgentDefinition.hooks` and the `hooks` that each capability contributes.
The capability implements `wrap_tool_execute`, so it runs for Ovid tools, MCP tools, and passthrough tools.
It is the only place that runs tool hooks and the [permission policy](../guides/control-permissions.md) of the agent.
[Tool hooks](extensions.md#tool-hooks) gives the hook contract.

The capability maps the hook decisions to Pydantic AI values:

| Hook value | Pydantic AI value |
| --- | --- |
| `Deny(message)` | `SkipToolExecution(ToolDenied(message))`, which records a tool result with the outcome `denied` |
| `RequireApproval(reason, metadata)` | `ApprovalRequired`, unless the user approved the call or an answer for the session covers it |
| `Proceed(arguments)` | The arguments that the tool validator returns for the new JSON arguments |
| A `ToolResult` from `handle_after_tool` or `handle_tool_error` | A `ToolReturn` with `content` and `files` as the return value and `metadata` out of band |

The `ApprovalRequired` metadata carries the `ToolApproval` of the decision under the key `ovid_hook_approval`.
The result conversion reads this key and gives the request its `approval` and the decision `metadata`.

The capability catches each failure of the tool handler except `SkipToolExecution`, `CallDeferred`, and `ApprovalRequired`.
It reads the Ovid `ToolExecutionError` from the `__cause__` chain.
A Pydantic AI `ToolRetryError`, `ModelRetry`, or `ValidationError` without an Ovid error in its chain is a retry, not a failure.
Pydantic AI does not call `on_tool_execute_error` for `ToolFailed` or `ModelRetry`, so the capability uses `wrap_tool_execute`.

## Message conversion

Import from `ovid_core.adapters.pydantic_ai.messages`.

```text
def convert_message_from_pydantic(value: ModelMessage) -> AgentMessage
def convert_message_to_pydantic(value: AgentMessage) -> ModelMessage
```

Both functions convert:

- message parts
- identities
- timestamps
- usage
- provider metadata
- finish reasons
- message state

The state conversion is exact in both directions.
`ModelRequest.state` maps to `AgentMessage.state` with the values `complete` and `interrupted`.
`ModelResponse.state` maps with the values `complete`, `interrupted`, `incomplete`, and `suspended`.
An `interrupted` message keeps its state after a store round trip, so Pydantic AI can close the unanswered tool calls on the next run.

`convert_message_from_pydantic` does not raise for a part kind that Ovid Core does not model.
It converts that part to an `OpaqueRequestPart` or an `OpaqueResponsePart`.
It also converts a part to an opaque part when the typed Ovid part cannot hold its value.
Examples are a request part with more data than the typed part holds, a capability load call without an ID, and a tool call with an empty tool name.
`convert_message_to_pydantic` restores the same upstream part from the payload of an opaque part.

The conversion of these parts is exact, except for part timestamps:

- `OpaqueRequestPart` and `OpaqueResponsePart`
- `NativeToolCallPart`, `NativeToolReturnPart`, and `FilePart`
- A `UserPromptPart` with a tuple of content items
- The content of a `ToolReturnPart` that holds files
- The `metadata` of a `ToolReturnPart` that holds a JSON value

`convert_message_to_pydantic` selects the Pydantic AI subclass for a provider-run tool part from `tool_kind`.
For example, `tool_kind='tool-search'` restores a `NativeToolSearchCallPart`.

Other typed parts do not keep each Pydantic AI field.
[Pydantic AI fields that typed parts do not keep](runtime.md#pydantic-ai-fields-that-typed-parts-do-not-keep) lists those fields.

`convert_message_from_pydantic` raises `ProviderError` only for these conditions:

- A run ID or a conversation ID that is not a UUID.
- Usage data that Ovid Core cannot normalize.
- A part with a value that Pydantic AI cannot serialize to JSON.

`convert_message_to_pydantic` raises `ProviderError` for an invalid normalized conversion, such as a changed opaque payload.
It also raises `ProviderError` for a message with an `AppEntryPart`, because the model never receives app entries.
The runtime leaves such messages out of the history that it gives to Pydantic AI.

## Result conversion

Import `convert_result_from_pydantic` from `ovid_core.adapters.pydantic_ai.results`.

```text
def convert_result_from_pydantic[Output](
    value: AgentRunResult[Output] | AgentRunResult[Output | DeferredToolRequests],
    *,
    approvals: Mapping[str, ToolApproval] = {},
    transcript: RunTranscript = RunTranscript(),
) -> RunResult[Output] | DeferredRunResult
```

`convert_result_from_pydantic`:

- converts the new messages and their usage
- converts UUIDs
- sorts metadata keys
- returns `DeferredRunResult` when the output is a Pydantic AI `DeferredToolRequests`
- validates the complete Ovid result

`approvals` maps a call ID to the Ovid approval of a tool that requires approval.
The runtime records these values when the run pauses and sets `DeferredToolRequest.approval` from them.

`transcript` gives the Ovid history of the run and the messages that start the run delta before the Pydantic AI messages.
The runtime uses it to keep app entries in the result history, and to start the delta with the closing request of interrupted calls and the app entries of the run.
The default `RunTranscript()` converts the history from the Pydantic AI messages.

Invalid upstream state raises `ProviderError`.

### Partial transcripts

`PydanticAIAgentRuntime.stream` wraps the upstream run in Pydantic AI `capture_run_messages()`.
When the run raises an error or is cancelled, the stream builds a `PartialRunResult` from the captured messages before it raises the normalized error.
`PydanticAIStream.get_partial()` returns it.

Pydantic AI marks the message that the run stopped in:

- A stream that stops during a response gives a response with `state='interrupted'`.
- A cancellation during tool execution gives a request with `state='interrupted'`, which holds the tool results that finished.
- A response that crossed a token or cost limit gets `state='interrupted'`.

The adapter normalizes the error first, and the boundary response uses only the normalized message.
A context-window error from a provider normalizes to `ContextWindowError` in a stream, as in `run`.

### Transcript journal

`PydanticAIAgentRuntime.stream` adds an internal per-run capability when the call has a `RunJournal`.
The capability uses the run ID of the run and the request that closes pending calls on a new prompt, when there is one.
It has the ID `ovid_core.transcript_journal`.

The capability takes the `outermost` position, inside the per-run usage tracking capability.
Thus the usage check runs before the journal records a tool call, and the journal wraps every other capability.

The capability uses these Pydantic AI hooks:

| Hook | Journal write |
| --- | --- |
| `before_run` | Keeps the `RunStartedEntry` for the first append of the run. |
| `prepare_model_request` | `StepCommittedEntry` with the request and each run message that no step holds yet. Pydantic AI runs this hook after it records the instruction baseline or changes, model settings changes, tool changes, and capability loads on the request, and before the model call. |
| `after_node_run` | `StepCommittedEntry` with the new run messages, for example the model response. |
| `wrap_tool_execute` | `ToolIntentEntry` before the handler, and `ToolSettledEntry` after it. |

The intent append completes before the tool runs.
The settle entry comes from `wrap_tool_execute` because Pydantic AI does not call `after_tool_execute` or `on_tool_execute_error` for `ToolFailed`, `ModelRetry`, `SkipToolExecution`, `ApprovalRequired`, or `CallDeferred`.
The capability hooks into Pydantic AI tool execution, so it records Ovid tools, passthrough Pydantic AI tools, and MCP tools.
The run messages are the messages with the run ID of the run, converted with `convert_message_from_pydantic`.
[Step commits](persistence.md#step-commits) describes the entries and the end-of-run writes.

`PydanticAIToolsetAdapter.get_idempotency_key(name, arguments)` returns the idempotency key of a call to an Ovid tool of the latest tool listing.
It returns `None` for a tool that the listing does not contain and for arguments that are not valid.

## Usage conversion

Import from `ovid_core.adapters.pydantic_ai.usage`.

| Function | Contract |
| --- | --- |
| `convert_request_usage_from_pydantic(value, provider_namespace=..., model_name=...)` | Normalizes one request, preserving provider details under the supplied namespace and the name of the serving model. |
| `convert_usage_from_pydantic(value, requests)` | Returns the upstream run total with the provider details and models of the normalized requests. Rejects a total that differs from the requests, or that is lower when requests are missing. |
| `convert_aggregate_usage_from_pydantic(value)` | Converts aggregate counters when request detail is unavailable. |

Invalid or inconsistent provider usage raises `ProviderError`.

## Fallback compilation

Import `compile_fallback_model` from `ovid_core.adapters.pydantic_ai.routing`.

```text
def compile_fallback_model(
    *,
    model_id: str,
    handles: Sequence[ModelHandle],
) -> ModelHandle
```

The function returns one handle without a change.

For multiple handles, the function creates a Pydantic AI `FallbackModel` that keeps the candidates in order.
`DefaultAgentCompiler` does not run this model in an agent.
It runs the first candidate and moves to the other candidates with the `ModelFallback` capability and the same fallback policy.
The new handle reports capabilities that all candidates support.
For handles with resolvers, the compiler selects current candidate models before each new logical request.
It creates a replacement `FallbackModel` only when a candidate changes.
The candidate order and fallback policy remain unchanged.

Its context window is the smallest candidate window when every candidate supplies metadata.
It is unknown when any candidate window is unknown.

Authentication and invalid-request errors stop the route.
Other applicable final errors can move to the next model.

## AG-UI bridge

Import from `ovid_core.adapters.pydantic_ai.ag_ui` when building a custom transport.

- `AGUINativeEvent` aliases Pydantic AI's `NativeEvent`.
- `CompletionCallback[Output]` is an async callback receiving normalized `RunResult[Output] | DeferredRunResult`.
- `AGUIDeferredToolsError` is the `AgentRunError` that ends a run that pauses for a deferred tool call.
- `AGUIAuthorityError` reports client attempts to control server-authoritative run state.
- `PydanticAIAGUIRun(agent, agent_id, body, accept)` parses trusted AG-UI input and requires a Pydantic AI runtime.

`PydanticAIAGUIRun` exposes:

- the deterministic `conversation_id`
- `stream_native_events(deps, messages, conversation_id)`
- `stream(events, on_complete=...)`
- `build_streaming_response(events)`
- `get_partial()`, which returns the `PartialRunResult` of a failed or cancelled `stream_native_events`, or `None`

The bridge uses `upstream_agent` without `DeferredToolRequests` in its output types.
A pause therefore ends the native stream with `AGUIDeferredToolsError`.

Most applications should use `create_ag_ui_app` instead.

## Starlette boundary

Low-level Starlette factories are available for applications that require a concrete `Starlette` return type:

- `ovid_core.adapters.starlette.app.create_starlette_app(...)`
- `ovid_core.adapters.starlette.ag_ui.create_starlette_ag_ui_app(...)`

These factories use the same arguments as the high-level server factories.
They do not check optional dependencies.

Use the high-level factories unless your application needs a concrete Starlette object.

`ovid_core.adapters.starlette.http` also exposes transport helpers for custom Starlette adapters:

- `read_json_body(request, *, max_body_bytes, timeout_seconds) -> bytes`
- `build_request_context(request) -> RequestContext`
- `BodyTooLargeError`
- `ClientAuthorityError`
- `InvalidRequestError`
- `UnsupportedMediaTypeError`

These helpers enforce the same request-body and authority rules as the built-in transports.

## Codex adapter

See [Codex subscription](codex.md) for `CodexSubscriptionModelFactory`.
