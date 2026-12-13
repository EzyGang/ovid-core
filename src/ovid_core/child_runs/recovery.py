from dataclasses import dataclass

from ovid_core.child_runs.models import BackgroundChildRecord, ChildRunMetadata, ChildRunResult, ChildRunStore
from ovid_core.journal import ConversationJournal, RunEndOutcome
from ovid_core.messages.models import TextPart, ToolReturnPart, UserPromptPart
from ovid_core.persistence import ConversationStore
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.usage.models import Usage


_PROMPT_CHARS = 200


@dataclass(frozen=True, slots=True, kw_only=True)
class RecoveredChild:
    """A background child that an earlier process started. Its journal gives its state and its output."""

    child_conversation_id: ConversationId
    parent_conversation_id: ConversationId
    parent_run_id: RunId | None
    profile: str

    async def record(self, store: ChildRunStore) -> BackgroundChildRecord:
        journal = await store.load_journal(self.child_conversation_id)
        prompt = next(
            (
                part.content
                for message in journal.messages
                for part in message.parts
                if isinstance(part, UserPromptPart) and isinstance(part.content, str)
            ),
            '',
        )

        return BackgroundChildRecord(
            child_conversation_id=self.child_conversation_id,
            parent_conversation_id=self.parent_conversation_id,
            parent_run_id=self.parent_run_id,
            profile=self.profile,
            prompt=prompt[:_PROMPT_CHARS],
            state=_get_state(journal),
            usage=_get_usage(journal),
            tool_calls=len(journal.tool_calls),
            last_tool=journal.tool_calls[-1].tool_name if journal.tool_calls else None,
            started_at=None,
            ended_at=None,
        )

    async def get_result(self, store: ChildRunStore) -> ChildRunResult | None:
        journal = await store.load_journal(self.child_conversation_id)
        match _get_state(journal):
            case 'deferred' | 'lost':
                return None
            case outcome:
                metadata = ChildRunMetadata(
                    child_conversation_id=self.child_conversation_id,
                    child_run_id=journal.runs[-1].run_id,
                    profile=self.profile,
                    outcome=outcome,
                    usage=_get_usage(journal),
                    duration_ms=0,
                    background=True,
                )
        output = next(
            (
                ''.join(part.content for part in message.parts if isinstance(part, TextPart))
                for message in reversed(journal.messages)
                if message.role == 'response'
            ),
            '',
        )

        return ChildRunResult(content=output, metadata=metadata.model_dump(mode='json'))


async def load_recovered_children(
    history_store: ConversationStore, parent_conversation_id: ConversationId
) -> dict[ConversationId, RecoveredChild]:
    """Read the background starts from the `task` results in the parent history."""
    children: dict[ConversationId, RecoveredChild] = {}
    for message in await history_store.load(parent_conversation_id):
        for part in message.parts:
            if not (isinstance(part, ToolReturnPart) and part.tool_name == 'task' and isinstance(part.metadata, dict)):
                continue
            if part.metadata.get('background') is not True:
                continue
            metadata = ChildRunMetadata.model_validate(part.metadata)
            children[metadata.child_conversation_id] = RecoveredChild(
                child_conversation_id=metadata.child_conversation_id,
                parent_conversation_id=parent_conversation_id,
                parent_run_id=message.run_id,
                profile=metadata.profile,
            )

    return children


def _get_state(journal: ConversationJournal) -> RunEndOutcome:
    """The last journal outcome. An open run has no task in this process, so it is lost."""
    return (journal.runs[-1].outcome if journal.runs else None) or 'lost'


def _get_usage(journal: ConversationJournal) -> Usage:
    requests = (message.request_usage for message in journal.messages if message.request_usage is not None)

    return Usage.from_requests(requests, tool_calls=len(journal.tool_calls))
