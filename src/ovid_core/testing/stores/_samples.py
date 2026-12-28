from collections.abc import Sequence
from datetime import UTC, datetime

from ovid_core.journal import JournalEntry, RunEndedEntry, RunEndOutcome, RunStartedEntry, StepCommittedEntry
from ovid_core.messages.models import AgentMessage, MessagePart, TextPart, UserPromptPart
from ovid_core.persistence import ConversationJournalStore
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.tools.deferred import DeferredToolRequest, DeferredToolRequests
from ovid_core.usage.models import RequestUsage


NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def build_prompt(conversation_id: ConversationId, text: str) -> AgentMessage:
    return AgentMessage(
        role='request', parts=(UserPromptPart(content=text),), conversation_id=conversation_id, timestamp=NOW
    )


def build_reply(conversation_id: ConversationId, *parts: MessagePart | str) -> AgentMessage:
    return AgentMessage(
        role='response',
        parts=tuple(TextPart(content=part) if isinstance(part, str) else part for part in parts),
        conversation_id=conversation_id,
        timestamp=NOW,
        request_usage=RequestUsage(input_tokens=10, output_tokens=5),
    )


def build_requests(tool_call_id: str) -> DeferredToolRequests:
    return DeferredToolRequests(
        calls=(DeferredToolRequest(tool_call_id=tool_call_id, tool_name='ask', arguments={}, kind='question'),)
    )


def build_run(run_id: RunId, messages: Sequence[AgentMessage], outcome: RunEndOutcome | None) -> list[JournalEntry]:
    entries: list[JournalEntry] = [
        RunStartedEntry(run_id=run_id, at=NOW),
        StepCommittedEntry(run_id=run_id, messages=tuple(messages)),
    ]
    if outcome is not None:
        entries.append(RunEndedEntry(run_id=run_id, outcome=outcome))

    return entries


async def append_run(
    store: ConversationJournalStore,
    conversation_id: ConversationId,
    *messages: AgentMessage,
    outcome: RunEndOutcome | None,
) -> RunId:
    run_id = RunId.new()
    await store.append_entries(conversation_id, build_run(run_id, messages, outcome))

    return run_id
