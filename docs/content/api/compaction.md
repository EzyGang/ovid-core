# Compaction

`CompactionCapability` summarizes the older messages of a conversation when the history becomes too large.
It uses the `SummarizingCompaction` capability of `pydantic-ai-harness`, and the Ovid model factory supplies the summary model.
An application can also write each summary with its own agent and prompt. [Agent summarizer](#agent-summarizer) describes this mode.
Import `CompactionCapability`, `CompactionResult`, and `SummaryAugmenter` from `ovid_core.compaction`.

## The capability

`CompactionCapability[Deps]` is a keyword-only dataclass. It has no tools.

| Field | Value |
| --- | --- |
| `id` | The capability ID. The default is `compaction`. |
| `summarizer` | A `ModelRef` for the summary model, an `AgentSummarizer`, or `None` to use the model of the request. The default is `None`. |
| `automatic` | `False` compacts only when the application calls `agent.compact`. The default is `True`. |
| `trigger_ratio` | The fraction of the context window that starts a compaction. It is greater than 0 and at most 1. |
| `trigger_tokens` | The estimated number of history tokens that starts a compaction. It is positive. |
| `context_window` | The context window in tokens, for `trigger_ratio` and for an `AgentSummarizer`. `None` uses the `context_window` of the `ModelHandle` of the agent, and then the window that the model catalog gives. A fallback route uses the smallest window of its candidates. |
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
A capability with a `ModelRef` summarizer that you add there raises `AgentConstructionError` when the agent is built.

### Summary augmenters

A `SummaryAugmenter` is `Callable[[tuple[AgentMessage, ...]], str]`.
It receives the messages that the compaction replaced, and returns text for the summary.
The compaction adds each text that is not empty to the end of the summary, with a blank line before it.
For example, an application can list the files that the replaced messages read or changed.

### Agent summarizer

`AgentSummarizer` writes the summary with an agent of the application.
Use it when the application must control the prompt text, the output limit, the retries, or the observability of the summary.
[`build_text_agent`](agents.md#agent-for-one-small-task) builds such an agent.

| Field | Value |
| --- | --- |
| `agent` | A `SummaryAgent`, for example an `OvidAgent[None, str]`. Its model settings limit the output of the summary. |
| `build_prompt` | A function that returns the prompt for a `SummaryRequest`. The default is `build_summary_prompt`. |
| `keep_recent_tokens` | The estimated number of recent tokens that the compaction keeps. |
| `prepared` | A `PreparedSummaries` object to write summaries in the background, or `None`. The default is `None`. |

`build_summary_prompt` asks for a summary with fixed sections, such as the goal, the progress, the decisions, and the next steps.
It gives the previous summary to the model, so the model updates it.
`SUMMARY_INSTRUCTIONS` is the fixed part of this prompt.

`SummaryRequest` has these fields:

- `messages`: the messages to summarize.
- `previous`: the summary of the messages before them, which the new summary replaces, or `None`.
- `instructions`: the `instructions` of `agent.compact`, or `None`.

`serialize_conversation(messages)` returns the messages as text for the prompt.
A placeholder with the media type replaces each image and each other file, so the prompt contains no file data.
The text keeps the first 2,000 characters of each tool result, and it leaves out the thinking of the model.
Use it in a `build_prompt` function of your own.

```python
from ovid_core.compaction import (
    SUMMARY_INSTRUCTIONS,
    AgentSummarizer,
    CompactionCapability,
    PreparedSummaries,
    SummaryRequest,
    build_summary_prompt,
)


def build_prompt(request: SummaryRequest) -> str:
    return f'{build_summary_prompt(request)}\n\nWrite the summary in English.'


summary_agent = await build_text_agent(
    'summary', model=summary_model, instructions=SUMMARY_INSTRUCTIONS, model_factory=model_factory
)
prepared = PreparedSummaries()
compaction = CompactionCapability[None](
    summarizer=AgentSummarizer(
        agent=summary_agent,
        build_prompt=build_prompt,
        keep_recent_tokens=20_000,
        prepared=prepared,
    ),
    trigger_tokens=170_000,
    context_window=200_000,
)
```

This mode has these rules:

- `keep_tokens`, `keep_messages` and `summary_prompt` raise `ValueError`, because the summarizer replaces them.
- The size of the history is the usage of the last response plus an estimate for each later message. A response from before the last compaction does not count, because it reports the replaced history.
- `estimate_message_tokens(message)` returns that estimate. It is four characters for each token, and 1,600 tokens for each image. It counts the full tool results and the thinking, which `serialize_conversation` shortens or leaves out.
- The kept messages never start with a tool result. When the limit falls on a tool result, they start after it.
- When the summary agent fails, the run continues with the full history. When the history is larger than `context_window`, the run fails with the error of the summary agent.
- When the summary agent returns no text, the history stays the same.
- A summary agent that defers tool calls raises `SummaryDeferredError`.
- The summary is a `CompactionPart` without metadata.

With `prepared`, a run starts the summary in the background when the history is almost as large as the trigger.
The distance to the trigger is one eighth of it, with a minimum of 8,192 tokens and a maximum of 32,000 tokens.
At the trigger, the run waits for that summary and keeps the messages that came after it.
The run writes a new summary when the background summary failed, when it makes the history larger, or when the replaced messages changed.
Call `prepared.discard_pass(conversation_id)` after you store a manual compaction, and `prepared.aclose()` before you discard the agent.

## Compaction in a run

Before each model request, the capability estimates the size of the history.
When the size is larger than the trigger, it replaces the older messages with one summary message before the request.
The summary is a request `CompactionPart`. The harness marks it with metadata, so the Ovid history holds it as an `OpaqueRequestPart` with `part_kind='compaction'`.
The summary also replaces the first user message.

When the provider refuses a request that is larger than its context window, the capability compacts the history and the run sends the request again.
With `automatic=False`, a run never compacts its history.

The capability emits two capability events into the run event stream:

| Event | Payload |
| --- | --- |
| `compaction.started` | `messages` and `tokens` of the history before the compaction. |
| `compaction.completed` | `tokens` of the history after the compaction, and the `usage` of the summary run as an Ovid `Usage`. |

The summary run has its own usage.
The run result usage and the run usage limits do not include it, because the result usage is the total of the model requests of the run.
This total includes the requests whose responses the compaction removed.
Read the summary usage from the `compaction.completed` event.

A compaction does not always change the history.
When the history has no messages older than the kept messages, the history stays the same.
When the summary request fails, the run continues and the model request contains the full history.
The run does not raise an error for the failed summary.
In both cases, `compaction.completed` has the same `tokens` value as `compaction.started`, and the history contains no summary.
The harness records a failed summary on its `compact_messages` trace span with `compaction.skipped` set to `summary_failed`.

`RunResult.history` keeps the messages with app entries.
The app entries of the replaced messages go directly before the summary message, in their original order.
The model still never receives them.

## Manual compaction

`await agent.compact(messages, instructions=None)` compacts a history outside a run.
It uses the same capability settings and summary model.
It applies no trigger, and it also works with `automatic=False`. A history that is not longer than the kept messages comes back unchanged.
`instructions` tells the summary model what to keep.

The method returns a `CompactionResult`:

| Field | Value |
| --- | --- |
| `history` | The compacted history, with the app entries of the replaced messages directly before the summary message. |
| `tokens_before` | The estimated tokens of the model messages before the compaction. |
| `tokens_after` | The estimated tokens of the model messages after the compaction. |
| `usage` | The usage of the summary run. |
| `compacted` | `False` when the compaction found nothing to summarize and the history stays the same. |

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

## Context pruning

`ContextPruningCapability` replaces old and superseded tool results with short placeholders before a summary becomes necessary.
It makes no model call, and it keeps the provider prompt cache prefix stable where it can.
Import `ContextPruningCapability`, `PrunedResultStore`, `PrunedResult`, `InMemoryPrunedResultStore`, `PruneStub`, and `PruneOutcome` from `ovid_core.compaction`.
Import `prune_now` from `ovid_core.adapters.pydantic_ai`.

### Why pruning must protect the cache

A provider serves the unchanged start of a prompt from its prompt cache.
An edit changes the prompt from the edited message to the end, and the provider writes that part to the cache again.
A cache write costs about 1.25 times the input price, and a cache read costs about 0.1 times the input price.
Thus an edit deep in the history can cost more than it saves.
The gates below decide when an edit is worth its cache write.

### The capability

`ContextPruningCapability[Deps]` is a keyword-only dataclass. It has no tools.

| Field | Default | Value |
| --- | --- | --- |
| `id` | | The capability ID. It is required. |
| `originals` | | The `PrunedResultStore` that keeps the original of each pruned result. It is required. |
| `automatic` | `True` | Prune before each model request. With `False`, only `prune_now` prunes. |
| `stubs` | `{}` | A mapping from a tool name to a `PruneStub` that writes the summary of a pruned result. |

An agent accepts only one pruning capability, because a second `pruned` scheme handler raises `AgentConstructionError`.

### Fixed rules

The capability applies fixed rules. Two of them are fractions of the context window of the model:

| Rule | Value |
| --- | --- |
| Pressure trigger | 0.5 of the context window. |
| Protected recent tail | 0.2 of the context window. |
| Warm tail | 8,000 tokens after a superseded read. |
| Minimum batch | 16,000 tokens that a pressure batch must free. |
| Minimum result | 500 tokens. A smaller tool result is never pruned. |
| Cold cache | The cache lifetime of the request after the last response: 3,600 seconds for `1h`, otherwise 300 seconds. |

Before a model request, the adapter takes the context window from the request model.
When the window of the request model is unknown, the adapter does not prune automatically.
`prune_now` receives the window from the application.
The adapter reads the cache lifetime from `<route>_cache_messages` in the model settings of the request, for each route of `AnthropicPromptCacheCapability`.
A value of `1h` gives 3,600 seconds. A value of `5m`, `True`, or no value gives 300 seconds.

The rules have these reasons:

- The trigger of 0.5 starts a batch well before a summary at the end of the window is necessary.
- The tail of 0.2 keeps 40,000 tokens of a 200,000-token window, which is the protected window of oh-my-pi.
- The warm tail of 8,000 tokens is the warm window of oh-my-pi. A warm prune then costs at most one cache write of 8,000 tokens.
- The minimum batch of 16,000 tokens is the reclaim gate of hermes. A batch then frees enough room that the next batch is far away.
- The cold cache time follows the cache lifetime, because after it the next request writes the full prompt again. A provider that does not document its lifetime gets 300 seconds, which can cost one extra cache write.
- The minimum result of 500 tokens is more than ten times the size of a placeholder, so each prune frees real room.
- The two fractions scale with the window. The other rules are costs of one cache write or one placeholder, so they do not depend on the window.

### What the capability prunes

The capability reads only the messages from the newest compaction to the end.
It never changes instructions, user prompts, tool calls, response parts, app entries, or the newest request message.

A candidate is a tool result with these properties:

- Its outcome is `success` or `failed`.
- Its estimate is at least 500 tokens, and it has no attached files.
- Its metadata is `None` or a dict without the `ovid_pruned` marker.

A superseded read is a candidate of the core `read` tool with `url` in its metadata.
A later successful `read` result supersedes it when the later result reads the complete resource, or the same window of it.
A read is complete when `offset` is `None` or 1, `next_offset` is `None`, and `truncated` is false.
A later successful file change also supersedes a read of the `file` scheme.
A file change is a tool result with a `changes` list in its metadata. One entry must have `path` or `destination` equal to `resource.path` of the read.
The planner compares the paths as strings.

An aged result is a candidate before the protected tail.
The protected tail is the newest messages whose estimates add up to at most 0.2 of the context window.

### Gates

The capability uses the first gate that applies:

| Gate | Condition | Prune |
| --- | --- | --- |
| `manual` | `prune_now` runs. | Every superseded read and every aged result. No trigger and no reclaim minimum apply. |
| `cold_cache` | The last response is older than the cache lifetime, or the request model is not the model of the last response. | Every superseded read. Above the trigger, also every aged result. |
| `pressure` | The history estimate is at or above the trigger. | Every superseded read and every aged result in one batch, when the batch frees at least 16,000 tokens. |
| `warm_tail` | No other gate applies. | Only a superseded read whose later messages add up to at most 8,000 tokens. |

The history estimate is the input and output tokens of the last response plus an estimate of the later messages.
A cold cache needs a full cache write in all cases, so the cold gate applies no reclaim minimum.
After a batch, the next batch needs 16,000 tokens of new candidates behind the moving tail, so batches stay far apart without stored state.

### Placeholders and originals

A placeholder has the form `[Pruned: <summary>. Read pruned://<tool_call_id> to get the original output.]`.
It depends only on the call, the result metadata, and the estimate, so it has the same bytes in every later request.
The default summary of a superseded read is `read result for <url>, about <N> tokens, replaced by a later read of the same resource`.
When a file change superseded the read, the summary ends with `replaced by a later change of the same file`.
The default summary of an aged result is `<tool> result, about <N> tokens`.
A `PruneStub` is `Callable[[ToolCallPart, ToolReturnPart], str | None]`. It returns the summary, or `None` for the default summary.

The pruned result keeps its outcome and its call ID.
Its metadata gets the marker `ovid_pruned` with the `reason` and the `tokens` of the prune.

The capability puts each original into `originals` before it changes a message, so no placeholder points to a missing original.
`PrunedResultStore` has two async methods:

- `put(conversation_id, result)` keeps the first `PrunedResult` for a conversation and a call ID, and ignores a later one.
- `get(conversation_id, tool_call_id)` returns the `PrunedResult`, or `None`.

`InMemoryPrunedResultStore` keeps the originals in memory. An application with files gives its own store.

The capability contributes the `pruned://<tool_call_id>` scheme to the `read` tool.
The model can read it only when the agent also has `ReadCapability`.
An unknown call ID gives a `not_found` read error.

### Events and commits

Each prune before a model request emits one `context_pruning.applied` capability event.
Its payload has `gate`, `superseded`, `aged`, `tokens_before`, `tokens_after`, `rewritten_tokens`, and `first_changed_index`.

A prune in a run changes a message that the run journal already committed.
The journal, the server commit, and `RunResult.history` treat a pruned copy as the same message as its original.
Thus the step commits keep the original result once, the stored history holds the pruned copy, and app entries stay in place.

### Manual prune

`await prune_now(capability, conversation_id=..., messages=history, now=datetime.now(UTC), context_window=window)` prunes a history between runs.
`context_window` is the window of the model that receives the history, in tokens. It sets the size of the protected tail.
It needs no run context. It returns a `PruneOutcome` with the new `messages` and the fields of the event, with `gate='manual'`.
When nothing is eligible, `gate` and `first_changed_index` are `None`, and `messages` is the same history.
The function does not store the history. Commit `outcome.messages` to your conversation store.

```python
from datetime import UTC, datetime

from ovid_core.adapters.pydantic_ai import prune_now
from ovid_core.compaction import ContextPruningCapability, InMemoryPrunedResultStore

pruning = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore(), automatic=False)
outcome = await prune_now(
    pruning, conversation_id=conversation_id, messages=history, now=datetime.now(UTC), context_window=200_000
)
```

## Provider-native compaction

`OpenAICompactionCapabilityConfig` and `AnthropicCompactionCapabilityConfig` ask the provider to compact the context.
Use them together with `CompactionCapability` in one agent only when its trigger is larger than the trigger of the provider.
When you use both, `CompactionCapability` runs first, before the model request.
The provider then compacts the request that it receives, so the history can be compacted two times.
