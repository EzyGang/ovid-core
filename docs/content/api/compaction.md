# Compaction

`CompactionCapability` summarizes the older messages of a conversation when the history becomes too large.
It uses the `SummarizingCompaction` capability of `pydantic-ai-harness`, and the Ovid model factory supplies the summary model.
Import `CompactionCapability`, `CompactionResult`, and `SummaryAugmenter` from `ovid_core.compaction`.

## The capability

`CompactionCapability[Deps]` is a keyword-only dataclass. It has no tools.

| Field | Value |
| --- | --- |
| `id` | The capability ID. It is required. |
| `summarizer` | A `ModelRef` for the summary model, or `None` to use the model of the request. The default is `None`. |
| `trigger_ratio` | The fraction of the context window that starts a compaction. It is greater than 0 and at most 1. |
| `trigger_tokens` | The estimated number of history tokens that starts a compaction. It is positive. |
| `context_window` | The context window for `trigger_ratio`, in tokens. `None` uses the window that the model catalog gives for the request model. |
| `keep_tokens` | The minimum number of recent message tokens that the compaction keeps. |
| `keep_messages` | The number of recent messages that the compaction keeps. |
| `summary_prompt` | The prompt template for the summary. It must contain `{messages}`. `None` uses the harness prompt. |
| `summary_augmenters` | A tuple of `SummaryAugmenter` functions. The default is `()`. |

Set exactly one of `trigger_ratio` and `trigger_tokens`.
Set at most one of `keep_tokens` and `keep_messages`.
When you set neither, the compaction keeps the last 20 messages.
The constructor raises `ValueError` for an invalid combination or value.

An agent accepts only one `CompactionCapability`.
A second one raises `AgentConstructionError` when the agent is built.

```python
from ovid_core.compaction import CompactionCapability
from ovid_core.routing import ModelRef

compaction = CompactionCapability[None](
    id='compaction',
    summarizer=ModelRef(name='fast'),
    trigger_ratio=0.8,
    keep_tokens=20_000,
)
```

### Summary model

`AgentFactory.prepare` and `AgentFactory.build` resolve `summarizer` through the model router and the `ModelFactory` of the agent factory.
The summary request therefore uses the configured provider and credentials, which include Codex subscription authentication.
The adapter resolves the model again before each summary, so a rotated credential applies.
`AgentFactory.extend_prepared` does not resolve models.
A capability with a `summarizer` that you add there raises `AgentConstructionError` when the agent is built.

### Summary augmenters

A `SummaryAugmenter` is `Callable[[tuple[AgentMessage, ...]], str]`.
It receives the messages that the compaction replaced, and returns text for the summary.
The compaction adds each text that is not empty to the end of the summary, with a blank line before it.
For example, an application can list the files that the replaced messages read or changed.

## Compaction in a run

Before each model request, the capability estimates the size of the history.
When the size is larger than the trigger, it replaces the older messages with one summary message before the request.
The summary is a request `CompactionPart`. The harness marks it with metadata, so the Ovid history holds it as an `OpaqueRequestPart` with `part_kind='compaction'`.
The harness also keeps the first user message in front of the summary.

The capability emits two capability events into the run event stream:

| Event | Payload |
| --- | --- |
| `compaction.started` | `messages` and `tokens` of the history before the compaction. |
| `compaction.completed` | `tokens` of the history after the compaction, and the `usage` of the summary run as an Ovid `Usage`. |

The summary run has its own usage.
The run result usage and the run usage limits do not include it, because the result usage is the sum of the usage of the run messages.
Read the summary usage from the `compaction.completed` event.

`RunResult.history` keeps the messages with app entries.
The app entries of the replaced messages go directly before the summary message, in their original order.
The model still never receives them.

## Manual compaction

`await agent.compact(messages, instructions=None)` compacts a history outside a run.
It uses the same capability settings and summary model.
It applies no trigger. A history that is not longer than the kept messages comes back unchanged.
`instructions` tells the summary model what to keep.

The method returns a `CompactionResult`:

| Field | Value |
| --- | --- |
| `history` | The compacted history, with the app entries of the replaced messages directly before the summary message. |
| `tokens_before` | The estimated tokens of the model messages before the compaction. |
| `tokens_after` | The estimated tokens of the model messages after the compaction. |
| `usage` | The usage of the summary run. |

An agent without a `CompactionCapability` raises `CompactionUnavailableError`.
A provider failure raises the same normalized errors as a run, for example `ProviderError`.
The method does not store the result. Commit `result.history` to your conversation store.

## Session hooks

Run a manual compaction in `SessionHookRunner.compact` to let session hooks cancel or change it:

```python
from ovid_core.sessions import CompactionRequest, SessionContext, SessionHookRunner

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
    compact=lambda request: agent.compact(request.history, instructions=request.instructions),
)
```

A `CompactionDecision` result means that a hook cancelled the compaction, and the history stays the same.

A compaction in a run does not call session hooks.
The session hooks belong to a server registration, and a run does not receive them.

## Provider-native compaction

`OpenAICompactionCapabilityConfig` and `AnthropicCompactionCapabilityConfig` ask the provider to compact the context.
Do not use them together with `CompactionCapability` in one agent.
When you use both, `CompactionCapability` runs first, before the model request.
The provider then compacts the request that it receives, so the history can be compacted two times.
