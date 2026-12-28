from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from ovid_core.conversation_tree import ContextEntry, ConversationEntry, ConversationTree, ForkOrigin, MessageEntry
from ovid_core.errors import PersistenceError
from ovid_core.identifiers import ConversationId, EntryId
from ovid_core.journal import (
    ConversationJournal,
    JournalEntry,
    RunEndedEntry,
    RunStartedEntry,
    StepCommittedEntry,
    ToolIntentEntry,
    ToolSettledEntry,
)
from ovid_core.messages.models import AgentMessage
from ovid_core.models import BaseModel
from ovid_core.runtime.identifiers import RunId
from ovid_core.tools.deferred import DeferredToolRequests


class LeafRecord(BaseModel):
    kind: Literal['leaf'] = 'leaf'
    leaf_id: EntryId | None
    origin: ForkOrigin | None = None


class PendingRecord(BaseModel):
    """The calls that wait for an answer at the present leaf, or `None` after the answer."""

    kind: Literal['pending'] = 'pending'
    requests: DeferredToolRequests | None


ConversationRecord = Annotated[
    MessageEntry
    | ContextEntry
    | LeafRecord
    | PendingRecord
    | RunStartedEntry
    | ToolIntentEntry
    | ToolSettledEntry
    | RunEndedEntry,
    Field(discriminator='kind'),
]

_RECORD = TypeAdapter[ConversationRecord](ConversationRecord)


def encode_record(record: ConversationRecord) -> bytes:
    return _RECORD.dump_json(record)


def decode_record(payload: str | bytes) -> ConversationRecord:
    try:
        return _RECORD.validate_json(payload)
    except ValidationError as error:
        raise PersistenceError('A stored conversation record is not valid') from error


class ConversationLog:
    """The state of one conversation, built from its records in the order in which the store added them.

    The method of an operation changes this state and returns the new records. The store must then keep all of them in
    one transaction, or drop this object, because the object does not know whether the write failed.
    """

    def __init__(self, conversation_id: ConversationId, records: Iterable[ConversationRecord] = ()) -> None:
        self._conversation_id = conversation_id
        self._entries: list[ConversationEntry] = []
        self._leaf_id: EntryId | None = None
        self._origin: ForkOrigin | None = None
        self._pending: dict[EntryId | None, DeferredToolRequests | None] = {}
        self._journal: list[JournalEntry] = []
        self._run_anchors: dict[RunId, EntryId | None] = {}
        self._started_run: RunId | None = None
        self._tree: ConversationTree | None = None
        for record in records:
            self._apply(record)

    @property
    def tree(self) -> ConversationTree:
        if self._tree is None:
            self._tree = ConversationTree(
                conversation_id=self._conversation_id,
                leaf_id=self._leaf_id,
                entries=tuple(self._entries),
                origin=self._origin,
            )

        return self._tree

    @property
    def history(self) -> tuple[AgentMessage, ...]:
        return self.tree.get_history(self._leaf_id)

    @property
    def pending(self) -> DeferredToolRequests | None:
        return self._pending.get(self._leaf_id)

    def build_journal(self) -> ConversationJournal:
        """A run is on the active path when its first entry is, or its start for a run that added no entry."""
        path = {None, *(entry.id for entry in self.tree.get_path(self._leaf_id))}
        journal = ConversationJournal.from_entries(self.history, self._journal)
        runs = (run.model_copy(update={'on_path': self._run_anchors[run.run_id] in path}) for run in journal.runs)

        return journal.model_copy(update={'runs': tuple(runs)})

    def append_messages(self, messages: Iterable[AgentMessage]) -> tuple[ConversationRecord, ...]:
        added: list[ConversationRecord] = []
        for message in messages:
            now = datetime.now(UTC)
            entry = MessageEntry(id=EntryId.new(), parent_id=self._leaf_id, created_at=now, message=message)
            self._apply(entry)
            added.append(entry)

        return tuple(added)

    def commit(
        self, messages: Iterable[AgentMessage], history: tuple[AgentMessage, ...]
    ) -> tuple[ConversationRecord, ...]:
        added = self.append_messages(messages)
        if self.history == history:
            return added

        now = datetime.now(UTC)
        context = ContextEntry(id=EntryId.new(), parent_id=self._leaf_id, created_at=now, history=history)
        self._apply(context)

        return (*added, context)

    def append_entries(self, entries: Sequence[JournalEntry]) -> tuple[ConversationRecord, ...]:
        """The messages of a step become entries of the tree, so the step itself needs no record."""
        added: list[ConversationRecord] = []
        for entry in entries:
            if isinstance(entry, StepCommittedEntry):
                added.extend(self.append_messages(entry.messages))
            else:
                self._apply(entry)
                added.append(entry)

        return tuple(added)

    def set_pending(self, requests: DeferredToolRequests | None) -> tuple[ConversationRecord, ...]:
        record = PendingRecord(requests=requests)
        self._apply(record)

        return (record,)

    def move_leaf(self, leaf_id: EntryId | None) -> tuple[ConversationRecord, ...]:
        self._require_entry(leaf_id)
        record = LeafRecord(leaf_id=leaf_id)
        self._apply(record)

        return (record,)

    def fork(self, entry_id: EntryId | None, *, new_conversation_id: ConversationId) -> tuple[ConversationRecord, ...]:
        """Return the records of the new conversation. This conversation does not change."""
        self._require_entry(entry_id)
        origin = ForkOrigin(conversation_id=self._conversation_id, entry_id=entry_id)

        return (
            *(_copy_entry(entry, new_conversation_id) for entry in self.tree.get_path(entry_id)),
            LeafRecord(leaf_id=entry_id, origin=origin),
            PendingRecord(requests=self._pending.get(entry_id)),
        )

    def _require_entry(self, entry_id: EntryId | None) -> None:
        if entry_id is not None and not self.tree.get_path(entry_id):
            raise PersistenceError(f'Conversation entry {entry_id} does not exist')

    def _apply(self, record: ConversationRecord) -> None:
        match record:
            case MessageEntry() | ContextEntry():
                self._entries.append(record)
                # A new child of a leaf with pending calls keeps these calls pending.
                self._pending[record.id] = self.pending
                self._leaf_id = record.id
                self._tree = None
                if self._started_run is not None:
                    self._run_anchors[self._started_run], self._started_run = record.id, None
            case LeafRecord():
                self._leaf_id, self._origin = record.leaf_id, record.origin or self._origin
                self._tree = None
            case PendingRecord():
                self._pending[self._leaf_id] = record.requests
            case RunStartedEntry():
                self._journal.append(record)
                self._run_anchors[record.run_id] = self._leaf_id
                self._started_run = record.run_id
            case _:
                self._journal.append(record)


def _copy_entry(entry: ConversationEntry, conversation_id: ConversationId) -> ConversationEntry:
    update = {'conversation_id': conversation_id}
    if isinstance(entry, MessageEntry):
        return entry.model_copy(update={'message': entry.message.model_copy(update=update)})

    return entry.model_copy(update={'history': tuple(message.model_copy(update=update) for message in entry.history)})
