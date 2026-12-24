# Usage, policy, and observability

## Request and aggregate usage

Import from `ovid_core.usage.models`.

`ProviderUsageDetails = dict[str, dict[str, NonNegativeInt]]`. The outer key is a provider namespace. Values remain non-negative integer counters.

### `RequestUsage`

All counters default to zero:

- `input_tokens`
- `output_tokens`
- `cache_read_tokens`
- `cache_write_tokens`
- `input_audio_tokens`
- `output_audio_tokens`
- `cache_audio_read_tokens`
- `provider_details`

`model_name: str | None = None` is the name of the model that served the response.

The `total_tokens` property adds `input_tokens` and `output_tokens`. It does not add cache and audio counters again.

### `Usage`

Adds `request_count` and `tool_calls` to the same token and provider-detail fields.
`models: dict[str, NonNegativeInt]` maps each serving model name to its response count. A request without `model_name` is not in `models`.
Public operations:

```text
Usage.from_requests(requests: Iterable[RequestUsage] = (), *, tool_calls: int = 0) -> Usage
usage.total_tokens -> int
usage.is_zero -> bool
usage + other -> Usage
usage.compute_delta_since(previous) -> Usage
```

`from_requests` counts and aggregates every request. Addition and delta operations apply to scalar counters, nested provider details, and `models`. Values are immutable.

## `UsageTracker`

Import from `ovid_core.usage.tracking`.

```text
UsageUpdateCallback = Callable[[UsageTracker, Usage], Awaitable[None]]

UsageTracker(
    *,
    limits: AgentUsageLimits | None = None,
    on_update: UsageUpdateCallback | None = None,
)
```

Public API:

| Member | Contract |
| --- | --- |
| `usage` | Local ledger for this tracker. |
| `aggregate_usage` | Root ledger for a child tracker. Otherwise, this is local usage. |
| `limits` | Root limits when this is a child. |
| `create_child(on_update=None)` | Creates an empty local ledger that forwards every delta exactly once to its parent. |
| `await add(delta)` | Atomically adds a non-zero delta, forwards it, enforces root aggregate limits, then calls the local callback. |
| `check_before_request()` | Rejects a request when an aggregate request or token counter has already reached its limit. |
| `check_before_tool_call()` | Rejects a tool call when the aggregate tool-call counter has reached its limit. |

Limit violations raise `UsageLimitError`.

Ovid Core cannot count a failed provider attempt when the provider supplies no usage. It includes every request that the provider reports.

`tool_calls` counts only the tool calls that complete successfully.
A call that returns a `failed` or `retried` tool result does not add to `tool_calls`.
The model request that follows the result adds to `request_count`.

## Runtime policy

Import from `ovid_core.policy`.

### `AgentRetryPolicy`

| Field | Default | Meaning |
| --- | --- | --- |
| `tools` | `2` | Retry budget of each tool. Refer to [Tool failure results](extensions.md#tool-failure-results). |
| `output` | `1` | Number of times the model can correct an invalid final output. |
| `tool_failures` | `'return'` | `'return'` sends each tool failure to the model as a tool result. `'raise'` stops the run with the Ovid tool error. |
| `error_max_chars` | `2000` | Positive maximum length of the failure text that the model receives. |

`tools` and `output` configure agent tool and output validation retries.
[`ProviderRetryPolicy`](#providerretrypolicy) configures provider request retries.

`AgentRetryPolicy(tools=0, output=0, tool_failures='raise')` stops the run on the first tool failure, unknown tool name, or invalid output.

### `AgentUsageLimits`

| Field | Default |
| --- | --- |
| `requests` | `50` |
| `tool_calls` | `None` |
| `input_tokens` | `None` |
| `output_tokens` | `None` |
| `total_tokens` | `None` |
| `per_request_input_tokens` | `None` |
| `count_tokens_before_request` | `False` |

Numeric limits are positive when present.

### `ProviderRetryPolicy`

| Field | Default | Meaning |
| --- | --- | --- |
| `max_attempts` | `4` | Positive number of attempts for one model request, the first attempt included. |
| `initial_delay_seconds` | `1.0` | Non-negative wait before the first retry when the provider does not give a wait. Each subsequent wait is two times longer. |
| `overload_initial_delay_seconds` | `10.0` | Non-negative wait before the first retry of an overloaded provider that does not give a wait. Each subsequent wait is two times longer. |
| `max_delay_seconds` | `60.0` | Non-negative maximum wait before a retry. |
| `recovery_delays_seconds` | `()` | Non-negative waits of the recovery cycles. An empty tuple turns the cycles off. |

The Pydantic AI adapter retries rate limits, unavailable providers, server errors, and connection failures.
It does not retry an exhausted quota, an invalid request, an authentication failure, or a context-window overflow.
It does not retry an error with the `x-should-retry: false` response header.
The Codex and Claude subscription routes keep this header.

When the login server refuses a subscription login during a run, the run stops at once.
A route then does not move to its next candidate.
When the login server cannot be reached, the adapter retries.

A 402 or 429 status is an exhausted quota when its error code, type, or message contains one of these texts, without regard to case:
`insufficient_quota`, `quota exceeded`, `out of budget`, `billing`, `usage limit reached`, `credit balance`, or `subscription_sharing_usage_limit_exceeded`.
An exhausted quota gets no retry on the same model, but a route moves to its next candidate.

Before a retry, the adapter waits for the `retry-after-ms` or `Retry-After` time that the provider sends.
Without such a header, it uses exponential backoff with random jitter, limited to `max_delay_seconds`.
An overloaded provider, which is a `ModelOverloadedError` or a 529 status, gets a backoff without jitter that starts at `overload_initial_delay_seconds`.
With the defaults, the waits are 10, 20, and 40 seconds.
When the provider asks for a wait longer than `max_delay_seconds`, the adapter does not retry.
The adapter also does not retry when the wait would end after the run timeout.

#### Recovery cycles

A recovery cycle starts when the retries and the route fallbacks are spent and the last failure is one that waiting can repair.
The cycle waits for the next value of `recovery_delays_seconds`, less a random part of up to half the value.
When the provider asks for a wait of 120 seconds or less, the cycle waits for that time instead.
Then the request starts again with a new attempt count.
On a route, the request starts again at the first candidate.
When no cycle is left, the run fails with the last error.
Each model request step has its own cycles.

An exhausted quota, an authentication failure, an invalid request, a content filter, and an `x-should-retry: false` answer never start a cycle.
Each cycle wait emits one `ProviderRetryEvent` with a `cycle` value.
An `AgentRunPolicy.timeout_seconds` value stops the run also during a cycle wait.

### `AgentRunPolicy`

| Field | Default | Meaning |
| --- | --- | --- |
| `retries` | `AgentRetryPolicy()` | Agent-loop retry counts. |
| `provider_retry` | `ProviderRetryPolicy()` | Provider request retries. |
| `limits` | `AgentUsageLimits()` | Aggregate run and nested-run limits. |
| `timeout_seconds` | `None` | Positive whole-run timeout when set. |
| `tool_timeout_seconds` | `30.0` | Positive default tool timeout. `None` disables the timeout. |
| `max_concurrency` | `None` | Positive concurrent run limit when set. |
| `end_strategy` | `'graceful'` | `early`, `graceful`, or `exhaustive` tool completion strategy. |

### `ProviderFailureKind`

`StrEnum` values: `AUTHENTICATION`, `RATE_LIMIT`, `TIMEOUT`, `UNAVAILABLE`, `INVALID_REQUEST`, and `UNKNOWN`. The Pydantic AI adapter uses these classifications to decide whether a fallback candidate is eligible.

## Observability

Import `ObservabilityConfig` from `ovid_core.observability`.

| Field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `'auto'` | `'auto'` instruments the agent when the application installed an OpenTelemetry tracer provider. `True` always instruments the agent. `False` never instruments it. |
| `include_content` | `False` | Include prompt, completion, binary, and model request parameter content. |
| `stream_thinking` | `True` | Emit a `ThinkingDeltaEvent` for model thinking text in agent streams. |
| `attributes` | `{}` | String attributes for the agent run span. |

When the agent has instrumentation, Ovid Core maps this value to Pydantic AI `InstrumentationSettings`.
The compiler resolves `'auto'` when it builds the agent.
The proxy and no-op tracer providers of the OpenTelemetry API do not count as installed.
The agent run span also gets the attribute `ovid.core.version`.
Exporters, resources, processors, Logfire, and other OpenTelemetry application setup remain outside core.
Content remains excluded unless explicitly enabled.
`stream_thinking` does not depend on `enabled`.
Set it to `False` when clients must not receive the thinking text of the model.
The run result keeps the thinking parts with both values.
[Observe agents](../guides/observability.md) shows the OpenTelemetry and Logfire setup.
