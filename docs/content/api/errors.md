# Errors

Import the general core error hierarchy from `ovid_core.errors`, and each domain error from its package: `ovid_core.relay`, `ovid_core.todo.errors`, `ovid_core.read`, `ovid_core.mcp`, and `ovid_core.child_runs`.

Errors contain source-safe messages. Adapters remove provider response bodies, credentials, headers, signed URLs, and protocol values when necessary.

Ovid Core does not convert cancellation to a normal error.

```text
OvidCoreError
├── ConfigurationError
│   └── PluginSecretError
├── CredentialError
│   └── AuthenticationError
│       ├── CodexAuthError
│       ├── ClaudeAuthError
│       │   └── ClaudeLoginRejectedError
│       └── ProviderLoginError
├── ProviderError
├── ResourceReadError
├── MCPServerUnavailableError
├── MCPSignInRequiredError
├── BackgroundChildError
├── PersistenceError
│   ├── PersistenceConflictError
│   └── TodoStoreError
├── ModelResolutionError
│   └── ProviderPackageError
├── AgentConstructionError
│   ├── AgentRebuildError
│   └── ExtensionCollisionError
├── AgentRunError
│   ├── AgentTimeoutError (also TimeoutError)
│   ├── ModelStopError
│   ├── UsageLimitError
│   │   └── ContextWindowError
│   ├── RunNotActiveError
│   ├── SummaryDeferredError
│   └── AgentRunInputError
│       ├── CompactionUnavailableError
│       ├── DeferredToolAnswerError
│       ├── NothingToResumeError
│       └── ResumeLimitError
├── ToolError
│   ├── ToolValidationError
│   └── ToolExecutionError
│       ├── ToolRetryError
│       └── ToolTimeoutError (also TimeoutError)
├── ToolApprovalRequired
├── ToolDeferred
├── PluginError
├── SessionHookError
├── TodoError
│   ├── TodoOperationError
│   │   ├── TodoTargetNotFoundError
│   │   ├── TodoDuplicateError
│   │   └── TodoLimitError
│   └── TodoConflictError
├── RelayError
│   ├── UnknownRelayRecipientError
│   ├── RelayCapacityError
│   ├── RelayUnavailableError
│   └── RelayAddressInUseError
└── TransportError
    └── ServerConstructionError
```

| Exception | Raised for |
| --- | --- |
| `OvidCoreError` | Common base for catch-all Ovid Core failures. |
| `ConfigurationError` | Unsupported schema versions and invalid migration behavior. |
| `PluginSecretError` | A secret reference in a plugin configuration that names no stored secret. It sets `name` and `field`. |
| `CredentialError` | Missing, unsupported, or failed credential resolution. |
| `AuthenticationError` | Unknown providers, invalid authentication flows, inactive sessions, and failed generic provider authentication. |
| `CodexAuthError` | Codex browser login, device login, token parsing, refresh, and credential-storage failures. |
| `ClaudeAuthError` | Claude browser login, code login, token refresh, an ended login, and credential-storage failures. |
| `ClaudeLoginRejectedError` | A Claude login with a wrong `state` or an authorization error. The flow session reports it as `rejected`. |
| `ProviderLoginError` | `ProviderRegistry.get_model_options()` when every connected provider refused its login, or when a provider cannot be reached. The message contains only provider labels and fixed text, so the server sends it with the code `authentication_error`. |
| `ProviderError` | Provider request failures after retries, and invalid or unsupported provider messages, usage, and results. Server code `provider_error`. |
| `ResourceReadError` | An expected failure of a resource handler. It sets `kind`, and the `read` tool gives the model diagnostic text. [Read resources](../guides/read-resources.md#errors) lists the kinds. |
| `MCPServerUnavailableError` | An MCP server that does not start or whose connection ended. It sets `server_id` and `reason`. |
| `MCPSignInRequiredError` | An MCP server that needs an OAuth sign-in. It sets `server_id`. |
| `BackgroundChildError` | An operation on a background child of another conversation, an unknown child, or a child in the wrong state. |
| `PersistenceError` | Invalid or unsupported persisted message records. |
| `PersistenceConflictError` | A conversation state save with an expected revision that does not match the stored revision. |
| `ModelResolutionError` | Unknown selectors, alias collisions, provider construction, Codex catalog, or incompatible model settings. |
| `ProviderPackageError` | An installed provider package that does not load. `ProviderRegistry.get_model_options()` leaves out its provider, and raises the error only when no other provider is connected. |
| `AgentConstructionError` | Agent or adapter extension compilation failures, and invalid Agent Skills libraries at run start. |
| `AgentRebuildError` | A configuration that changed during each of the three builds of a rebuilding agent. |
| `ExtensionCollisionError` | Duplicate capability, tool, or toolset IDs, and a tool name that two toolsets share. Server code `extension_collision`. |
| `AgentRunError` | Normalized agent execution failures. For an unexpected exception, the message is `Agent run failed` and `details` contains only `cause`, the class name of the exception. For an exception group, the first exception in the group decides the error. |
| `AgentTimeoutError` | Whole-run timeout. Catch this error as `AgentRunError` or built-in `TimeoutError`. |
| `ModelStopError` | A model response that ended without output that the run can use, for example at the output token limit or at a provider content filter. Its code is `model_stopped`, and its server error code is `agent_run_failed`. |
| `UsageLimitError` | Preflight or post-update aggregate usage limit violation. |
| `ContextWindowError` | A request that does not fit in the context window of the model. |
| `AgentRunInputError` | A run with neither a prompt nor resume input, or a prompt together with `InterruptedRunResume`. Steering content without an item. |
| `CompactionUnavailableError` | `OvidAgent.compact` for an agent without a `CompactionCapability`. |
| `RunNotActiveError` | `AgentStream.steer` or `AgentStream.follow_up` after the run ended. Server code `run_not_active`. |
| `SummaryDeferredError` | A summary agent of an `AgentSummarizer` that ended with deferred tool calls instead of a summary. |
| `DeferredToolAnswerError` | Resume answers that miss a pending call, name a call that is not pending, or do not match the call kind. |
| `NothingToResumeError` | An interrupted-run resume of a history without an interrupted run, or of a conversation with pending deferred calls. Server code `nothing_to_resume`. |
| `ResumeLimitError` | A server resume after `resume_restart_limit` or more stopped runs in a row. Server code `resume_limit_exceeded`. |
| `ToolError` | Base for Ovid tool failures. |
| `ToolValidationError` | Tool argument validation failure when `AgentRetryPolicy.tool_failures` is `'raise'`. |
| `ToolExecutionError` | Tool implementation or hook execution failure. A tool raises this error to report a failure that the model cannot correct with a new call. |
| `ToolRetryError` | A tool raises this error to tell the model to correct the call. It uses the tool retry budget. |
| `ToolTimeoutError` | Tool timeout. Catch this error as `ToolExecutionError` or built-in `TimeoutError`. |
| `ToolApprovalRequired` | A tool raises this signal to pause the run until the application approves the call. It is not a failure. |
| `ToolDeferred` | A tool raises this signal to give the call to the application, which supplies the result. It is not a failure. |
| `PluginError` | Plugin-boundary failure. Discovery, loading, `PluginHost.activate()`, `PluginHost.build_capabilities()`, and the service factories of a plugin set `plugin_id` and `phase` (`'discover'`, `'load'`, `'config'`, `'register'`, `'startup'`, `'build'`, or `'shutdown'`). A direct call of a capability factory that builds a capability with another ID sets only `plugin_id`. Other plugin failures leave both as `None`. |
| `SessionHookError` | A `handle_before_fork` or `handle_before_compact` session hook failed or exceeded its time limit. It sets `hook` and `phase`. [Hook failures](sessions.md#hook-failures) describes the rules. |
| `TodoError` | Base for Todo reduction and optimistic-concurrency failures. |
| `TodoOperationError` | Invalid operation for the current state or target status. |
| `TodoTargetNotFoundError` | Exact task or phase target is absent. |
| `TodoDuplicateError` | Duplicate phase name or globally duplicate task content. |
| `TodoLimitError` | Loaded or proposed state exceeds configured limits. |
| `TodoConflictError` | Store revision changed before a save or explicitly revisioned operation. |
| `TodoStoreError` | Source-safe custom Todo backend failure. |
| `RelayError` | Base for Relay connection and mailbox failures. |
| `UnknownRelayRecipientError` | Relay send to an address unavailable on the connection. |
| `RelayCapacityError` | Relay mailbox capacity rejection; accepted messages are never silently dropped. |
| `RelayUnavailableError` | Operation attempted through a closed or otherwise unavailable Relay connection. |
| `RelayAddressInUseError` | Duplicate live address registration in a Relay network. |
| `TransportError` | Normalized transport and server-runtime failure. |
| `ServerConstructionError` | Missing optional dependencies, incompatible agent runtime, or invalid server registration. |

The server reports these request conflicts with error codes and no public exception class:

- `conversation_busy`: the conversation has an active run. The error contains the `run_id` of that run.
- `duplicate_request`: an earlier run of the conversation used the same `client_request_id`. The error contains the `run_id` of that run. [Client request IDs](server.md#client-request-ids) describes the check.
- `steer_queue_full`: the conversation already holds 32 pending contents. Steering contents and reports share this limit. [Steering](server.md#steering) describes the queue.
- `nothing_pending`: a `continue_pending` request found no queued reports for the conversation. Queued steer content does not count. No run starts.

## Error codes

Each `OvidCoreError` has a `code` attribute with an `ErrorCode` value.
Import `ErrorCode` from `ovid_core.errors`.
The `retryable` property of a code is `True` when the same request can succeed later without a change.
A `RunFailedEvent` contains the code and the `retryable` value of the error that stopped the run.

| Code | Retryable | Error |
| --- | --- | --- |
| `usage_limit` | No | `UsageLimitError` |
| `context_window` | No | `ContextWindowError` |
| `provider_rate_limit` | Yes | `ProviderError` with `failure_kind=RATE_LIMIT` |
| `provider_unavailable` | Yes | `ProviderError` with `failure_kind=UNAVAILABLE`, and a `CodexAuthError`, `ClaudeAuthError`, `ProviderLoginError` or Codex catalog `ModelResolutionError` for a provider that cannot be reached |
| `provider_auth` | No | `CredentialError` and its subclasses, except for a provider that cannot be reached, and `ProviderError` with `failure_kind=AUTHENTICATION` |
| `provider_invalid_request` | No | `ProviderError` with `failure_kind=INVALID_REQUEST` |
| `provider_error` | No | `ProviderError` with `failure_kind=UNKNOWN` |
| `timeout` | Yes | `AgentTimeoutError`, `ProviderError` with `failure_kind=TIMEOUT`, and a server time limit |
| `cancelled` | No | A cancelled server run |
| `nothing_to_resume` | No | `NothingToResumeError` |
| `resume_limit_exceeded` | No | `ResumeLimitError` |
| `duplicate_request` | No | The server `duplicate_request` conflict |
| `extension_collision` | No | `ExtensionCollisionError` |
| `run_not_active` | No | `RunNotActiveError` |
| `steer_queue_full` | Yes | The server `steer_queue_full` conflict. The queue empties when the next run sends its content. |
| `model_stopped` | No | `ModelStopError` |
| `internal` | No | All other errors |

Server error responses keep their own codes, for example `provider_error` and `agent_run_failed`.
The codes `nothing_to_resume`, `resume_limit_exceeded`, `duplicate_request`, `extension_collision`, `run_not_active`, and `steer_queue_full` have the same value in both places.

## Model stops

A run raises `ModelStopError` when a model response stops without output that the run can use.
The message gives the stop reason, for example `The model ended the response early (stop reason: max_tokens)`.
`details` contains only these short values:

| Key | Meaning |
| --- | --- |
| `finish_reason` | The normalized finish reason: `length` or `content_filter`. |
| `stop_reason` | The stop reason that the provider sent, for example `max_tokens`. |
| `category` | The category of a content filter stop, when the provider sends one. |
| `output_tokens` | The number of output tokens of the stopped response, when the provider reports more than 0. |

A text value is in `details` only when it has 1 to 40 characters, and each character is a lowercase letter, a digit, or an underscore.
The error never contains the explanation of the provider, the response body, or the text of the model.

### Recovery after the output token limit

A response can reach the output token limit while the model still thinks.
When such a response has only thinking parts, or no parts, the run does not stop at once.
The run sends one follow-up request instead.
This request tells the model to make the next tool call or give the answer, and to split the remaining work into smaller steps.

The follow-up request is a normal model request.
The request limit, the usage limits, and the usage of the run include it.
For this request only, the run lowers the `thinking` effort by one level:

- `max` becomes `xhigh`.
- `xhigh` becomes `high`.
- `high` becomes `medium`.
- `medium` becomes `low`.
- `low`, `minimal`, `True`, and `False` do not change.

Before the follow-up request, the stream emits a `CapabilityEvent` with the event `ovid.output_limit_recovery`.
Its `payload` has the keys `finish_reason` and `effort`, for example `{"finish_reason": "length", "effort": "medium"}`.
`effort` is the `thinking` setting of the follow-up request, or `null` when the agent has no `thinking` setting.

The run history keeps the stopped response, so the stored conversation contains it.
No request sends a thinking-only response that stopped at the output token limit to the provider again, because its thinking can lack a provider signature.
The follow-up instruction is a Pydantic AI `RetryFeedbackPart`, which becomes an `OpaqueRequestPart` in an Ovid message.

The run raises `ModelStopError` when the follow-up response also stops at the output token limit with only thinking.
A response with text or a tool call that stops at the output token limit gets no follow-up request.

## Tool errors and the agent run

By default, a tool error does not come out of `OvidAgent.run` or `OvidAgent.stream`.
The adapter returns the failure to the model as a `failed` or `retried` tool result.
Refer to [Tool failure results](extensions.md#tool-failure-results) for the full rules.

A run raises `AgentRunError` when a tool has no retry budget left.
A run raises a tool error only for a host fault or when `AgentRetryPolicy.tool_failures` is `'raise'`.

## Provider errors

A run raises `ProviderError` when a provider request fails after the retries of `AgentRunPolicy.provider_retry`.
Authentication failures, unavailable credentials, timeouts, and context-window overflows keep their own error types.
A run raises `AuthenticationError` when the provider refuses the login.
When the login server cannot be reached, the run raises a `ProviderError` with `failure_kind=UNAVAILABLE`.
`ProviderError` has these attributes:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `failure_kind` | `ProviderFailureKind.UNKNOWN` | Classification of the failure. |
| `status_code` | `None` | Provider HTTP status. |
| `provider_code` | `None` | Error code that the provider sent. |
| `retry_after_seconds` | `None` | Wait in seconds that the provider asked for. |

The message states the failure kind, the status, and the requested wait.
It never contains the provider error message.
When a route has more than one candidate and all candidates fail, the run raises `AgentRunError`.

## Catching errors

Catch the narrowest useful boundary:

```python
from ovid_core.errors import ModelResolutionError

try:
    agent = await factory.build(definition)
except ModelResolutionError as error:
    report_configuration_problem(str(error))
```

Do not catch `BaseException`. In async code, allow `asyncio.CancelledError` to propagate.
