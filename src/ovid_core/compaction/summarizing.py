from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import takewhile
from typing import Protocol

from ovid_core.compaction.models import CompactionResult
from ovid_core.compaction.prepared import PreparedSummaries, PreparedSummary
from ovid_core.compaction.transcript import estimate_message_tokens, get_summary_text
from ovid_core.errors import SummaryDeferredError
from ovid_core.messages.models import (
    AgentMessage,
    CapabilityLoadReturnPart,
    CompactionPart,
    NativeToolCallPart,
    NativeToolReturnPart,
    RetryPromptPart,
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.models import BaseModel
from ovid_core.runtime.results import DeferredRunResult, RunResult
from ovid_core.usage.models import Usage


type SummaryAugmenter = Callable[[tuple[AgentMessage, ...]], str]


class SummaryRequest(BaseModel):
    """The messages to summarize, and the summary of the messages before them that the new summary replaces."""

    messages: tuple[AgentMessage, ...]
    previous: str | None = None
    instructions: str | None = None


class SummaryAgent(Protocol):
    """An `OvidAgent[None, str]` that writes the summary."""

    @abstractmethod
    async def run(self, prompt: str, *, deps: None) -> RunResult[str] | DeferredRunResult: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSummarizer:
    """Write each summary with an agent and a prompt of the application.

    The agent sets the model, the output limit, the retries, the instructions and the observability of the summary.
    `keep_recent_tokens` selects the recent messages that stay. When the limit falls on a tool result, the kept
    messages start after it, so one large result does not stay in the history.
    With `prepared`, a run writes the summary in the background before the history reaches the trigger.
    """

    agent: SummaryAgent
    build_prompt: Callable[[SummaryRequest], str]
    keep_recent_tokens: int
    prepared: PreparedSummaries | None = None

    async def write_summary(
        self, messages: tuple[AgentMessage, ...], *, instructions: str | None
    ) -> PreparedSummary | None:
        """Return `None` when no older messages need a summary, or when the agent returns no text."""
        previous, start = find_previous_summary(messages)
        # A model reads the history from the latest compaction, so the new summary must also replace that one.
        boundary = next(
            (index + 1 for index in reversed(range(start, len(messages))) if _is_provider_compaction(messages[index])),
            start,
        )
        cut = find_cut_point(messages, start=boundary, keep_recent_tokens=self.keep_recent_tokens)
        if cut <= boundary:
            return None

        request = SummaryRequest(messages=messages[start:cut], previous=previous, instructions=instructions)
        result = await self.agent.run(self.build_prompt(request), deps=None)
        if not isinstance(result, RunResult):
            raise SummaryDeferredError('the context summarizer deferred tool calls instead of returning a summary')
        if not result.output.strip():
            return None
        return PreparedSummary(covered=messages[:cut], summary=result.output.strip(), usage=result.usage)


def build_compaction_result(
    messages: tuple[AgentMessage, ...],
    summary: PreparedSummary | None,
    augmenters: tuple[SummaryAugmenter, ...],
) -> CompactionResult:
    """Replace the covered messages with one request that holds their standing system prompt and the summary.

    Without a summary, the result has the unchanged history.
    """
    tokens = estimate_context_tokens(messages)
    if summary is None:
        return CompactionResult(
            history=messages, tokens_before=tokens, tokens_after=tokens, usage=Usage(), compacted=False
        )

    entries = tuple(message for message in summary.covered if message.holds_app_entries)
    requests = takewhile(
        lambda message: message.role == 'request',
        (message for message in summary.covered if not message.holds_app_entries),
    )
    standing = takewhile(
        lambda part: isinstance(part, SystemPromptPart), (part for message in requests for part in message.parts)
    )
    text = '\n\n'.join(filter(None, (summary.summary, *(augmenter(summary.covered) for augmenter in augmenters))))
    replacement = AgentMessage(
        role='request', parts=(*standing, CompactionPart(content=text)), timestamp=datetime.now(UTC)
    )
    history = (*entries, replacement, *messages[summary.cut :])

    return CompactionResult(
        history=history,
        tokens_before=tokens,
        tokens_after=sum(estimate_message_tokens(message) for message in history),
        usage=summary.usage,
        compacted=True,
    )


def find_previous_summary(messages: tuple[AgentMessage, ...]) -> tuple[str | None, int]:
    """Return the latest written summary and the index of the first message to summarize after it.

    That message is the one with the summary when Pydantic AI merged it with the request after it.
    """
    for index in reversed(range(len(messages))):
        parts = messages[index].parts
        text = next((text for part in parts if (text := get_summary_text(part)) is not None), None)
        if text is not None:
            merged = any(get_summary_text(part) is None and not isinstance(part, SystemPromptPart) for part in parts)
            return text, index if merged else index + 1
    return None, 0


def estimate_context_tokens(messages: tuple[AgentMessage, ...]) -> int:
    """Return the usage of the last response plus an estimate for each later message.

    The result is an estimate for all messages when no response reports the size of the current history.
    """
    if any(_is_provider_compaction(message) for message in messages):
        return sum(estimate_message_tokens(message) for message in messages)

    summarized_at = next(
        (message.timestamp for message in reversed(messages) if any(map(get_summary_text, message.parts))), None
    )
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        usage = message.request_usage
        if usage is None or usage.total_tokens == 0:
            continue
        # A response that the compaction kept reports the size of the history before the summary.
        if summarized_at is not None and message.timestamp is not None and message.timestamp < summarized_at:
            break
        return usage.total_tokens + sum(estimate_message_tokens(item) for item in messages[index + 1 :])
    return sum(estimate_message_tokens(message) for message in messages)


def find_cut_point(messages: tuple[AgentMessage, ...], *, start: int, keep_recent_tokens: int) -> int:
    valid = tuple(index for index in range(start, len(messages)) if _is_cut_point(messages[index]))
    if not valid:
        return start

    accumulated = 0
    for index in range(len(messages) - 1, start - 1, -1):
        accumulated += estimate_message_tokens(messages[index])
        if accumulated >= keep_recent_tokens:
            return next((candidate for candidate in valid if candidate >= index), valid[-1])
    return valid[0]


def _is_cut_point(message: AgentMessage) -> bool:
    """Keep each tool result in the same span as its call, for function tools and native tools."""
    if message.role == 'response':
        called = {part.tool_call_id for part in message.parts if isinstance(part, NativeToolCallPart)}
        return all(part.tool_call_id in called for part in message.parts if isinstance(part, NativeToolReturnPart))
    return any(isinstance(part, UserPromptPart) for part in message.parts) and not any(
        isinstance(part, ToolReturnPart | CapabilityLoadReturnPart | RetryPromptPart) for part in message.parts
    )


def _is_provider_compaction(message: AgentMessage) -> bool:
    return message.role == 'response' and any(isinstance(part, CompactionPart) for part in message.parts)
