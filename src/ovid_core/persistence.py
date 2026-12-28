from abc import abstractmethod
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from ovid_core.conversation_log import ConversationLog as ConversationLog
from ovid_core.conversation_log import ConversationRecord as ConversationRecord
from ovid_core.conversation_log import decode_record as decode_record
from ovid_core.conversation_log import encode_record as encode_record
from ovid_core.conversation_tree import BranchTarget as BranchTarget
from ovid_core.conversation_tree import ContextEntry as ContextEntry
from ovid_core.conversation_tree import ConversationEntry as ConversationEntry
from ovid_core.conversation_tree import ConversationTree as ConversationTree
from ovid_core.conversation_tree import ForkOrigin as ForkOrigin
from ovid_core.conversation_tree import MessageEntry as MessageEntry
from ovid_core.conversation_tree import build_linear_tree as build_linear_tree
from ovid_core.conversation_tree import get_workspace_tool_names as get_workspace_tool_names
from ovid_core.conversation_tree import resolve_branch_target as resolve_branch_target
from ovid_core.conversation_turns import ConversationTurn as ConversationTurn
from ovid_core.conversation_turns import get_turns as get_turns
from ovid_core.errors import PersistenceError
from ovid_core.journal import (
    ConversationJournal,
    JournalEntry,
    RunEndedEntry,
    RunEndOutcome,
    RunStartedEntry,
    StepCommittedEntry,
)
from ovid_core.messages.models import AgentMessage
from ovid_core.runtime.identifiers import ConversationId, EntryId, RunId
from ovid_core.tools.deferred import DeferredToolRequests


class ConversationStore(Protocol):
    @abstractmethod
    async def load(self, conversation_id: ConversationId) -> tuple[AgentMessage, ...]: ...

    @abstractmethod
    async def append(self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None: ...


@runtime_checkable
class ConversationHistoryStore(ConversationStore, Protocol):
    @abstractmethod
    async def commit(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        history: tuple[AgentMessage, ...],
    ) -> None: ...


@runtime_checkable
class DeferredToolRequestStore(ConversationStore, Protocol):
    @abstractmethod
    async def load_deferred_requests(self, conversation_id: ConversationId) -> DeferredToolRequests | None: ...

    @abstractmethod
    async def save_deferred_requests(self, conversation_id: ConversationId, requests: DeferredToolRequests) -> None: ...

    @abstractmethod
    async def clear_deferred_requests(self, conversation_id: ConversationId) -> None: ...


@runtime_checkable
class ConversationJournalStore(ConversationHistoryStore, Protocol):
    @abstractmethod
    async def append_entries(self, conversation_id: ConversationId, entries: Sequence[JournalEntry]) -> None:
        """Store all entries, or none, and return only when they are durable."""

    @abstractmethod
    async def load_journal(self, conversation_id: ConversationId) -> ConversationJournal: ...


@runtime_checkable
class ConversationTreeStore(ConversationHistoryStore, Protocol):
    """A store that keeps the entries of each conversation as a tree with one durable active leaf.

    `load` returns the history of the path to the leaf, and `append` and `commit` add children of the leaf.
    """

    @abstractmethod
    async def load_tree(self, conversation_id: ConversationId) -> ConversationTree: ...

    @abstractmethod
    async def move_leaf(self, conversation_id: ConversationId, leaf_id: EntryId | None) -> None:
        """Return only when the new leaf is durable. An unknown entry raises `PersistenceError`."""

    @abstractmethod
    async def fork(
        self,
        conversation_id: ConversationId,
        entry_id: EntryId | None,
        *,
        new_conversation_id: ConversationId,
    ) -> None:
        """Copy the path to `entry_id` and its deferred record into a new conversation with the leaf `entry_id`."""


class RunJournal:
    """Append the journal entries of one run, and keep the messages that its step commits hold."""

    def __init__(
        self,
        *,
        store: ConversationJournalStore,
        conversation_id: ConversationId,
        client_request_id: str | None = None,
    ) -> None:
        self._store = store
        self._conversation_id = conversation_id
        self._run_id: RunId | None = None
        self.client_request_id = client_request_id
        self.messages: tuple[AgentMessage, ...] = ()

    async def append(self, *entries: JournalEntry) -> None:
        await self._store.append_entries(self._conversation_id, entries)
        for entry in entries:
            if isinstance(entry, RunStartedEntry):
                self._run_id = entry.run_id
            elif isinstance(entry, StepCommittedEntry):
                self.messages = (*self.messages, *entry.messages)

    async def end(self, outcome: RunEndOutcome) -> None:
        """Close the run. A run that wrote no entry has nothing to close."""
        if self._run_id is None:
            return

        await self.append(RunEndedEntry(run_id=self._run_id, outcome=outcome))


class MessageCodec:
    def encode(self, message: AgentMessage) -> bytes:
        return message.model_dump_json().encode()

    def decode(self, payload: bytes) -> AgentMessage:
        try:
            return AgentMessage.model_validate_json(payload)
        except ValidationError as error:
            message = 'Conversation message payload is invalid'
            raise PersistenceError(message) from error


class InMemoryConversationStore:
    def __init__(self) -> None:
        self._logs: dict[ConversationId, ConversationLog] = {}

    async def load(self, conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
        return self._get_log(conversation_id).history

    async def load_tree(self, conversation_id: ConversationId) -> ConversationTree:
        return self._get_log(conversation_id).tree

    async def append(self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None:
        self._get_log(conversation_id).append_messages(messages)

    async def commit(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        history: tuple[AgentMessage, ...],
    ) -> None:
        self._get_log(conversation_id).commit(messages, history)

    async def move_leaf(self, conversation_id: ConversationId, leaf_id: EntryId | None) -> None:
        self._get_log(conversation_id).move_leaf(leaf_id)

    async def fork(
        self,
        conversation_id: ConversationId,
        entry_id: EntryId | None,
        *,
        new_conversation_id: ConversationId,
    ) -> None:
        records = self._get_log(conversation_id).fork(entry_id, new_conversation_id=new_conversation_id)
        self._logs[new_conversation_id] = ConversationLog(new_conversation_id, records)

    async def append_entries(self, conversation_id: ConversationId, entries: Sequence[JournalEntry]) -> None:
        self._get_log(conversation_id).append_entries(entries)

    async def load_journal(self, conversation_id: ConversationId) -> ConversationJournal:
        return self._get_log(conversation_id).build_journal()

    async def load_deferred_requests(self, conversation_id: ConversationId) -> DeferredToolRequests | None:
        return self._get_log(conversation_id).pending

    async def save_deferred_requests(self, conversation_id: ConversationId, requests: DeferredToolRequests) -> None:
        self._get_log(conversation_id).set_pending(requests)

    async def clear_deferred_requests(self, conversation_id: ConversationId) -> None:
        self._get_log(conversation_id).set_pending(None)

    def _get_log(self, conversation_id: ConversationId) -> ConversationLog:
        return self._logs.setdefault(conversation_id, ConversationLog(conversation_id))
