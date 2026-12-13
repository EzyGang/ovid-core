from abc import abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from ovid_core.conversation_tree import BranchTarget as BranchTarget
from ovid_core.conversation_tree import ContextEntry as ContextEntry
from ovid_core.conversation_tree import ConversationEntry as ConversationEntry
from ovid_core.conversation_tree import ConversationTree as ConversationTree
from ovid_core.conversation_tree import ForkOrigin as ForkOrigin
from ovid_core.conversation_tree import MessageEntry as MessageEntry
from ovid_core.conversation_tree import build_linear_tree as build_linear_tree
from ovid_core.conversation_tree import get_workspace_tool_names as get_workspace_tool_names
from ovid_core.conversation_tree import resolve_branch_target as resolve_branch_target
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
        self._trees: dict[ConversationId, ConversationTree] = {}
        self._deferred_requests: dict[tuple[ConversationId, EntryId | None], DeferredToolRequests] = {}
        self._entries: dict[ConversationId, tuple[JournalEntry, ...]] = {}
        self._run_anchors: dict[RunId, EntryId | None] = {}
        self._uncommitted_runs: set[RunId] = set()

    async def load(self, conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
        tree = await self.load_tree(conversation_id)
        return tree.get_history(tree.leaf_id)

    async def load_tree(self, conversation_id: ConversationId) -> ConversationTree:
        return self._trees.get(conversation_id) or ConversationTree(
            conversation_id=conversation_id, leaf_id=None, entries=()
        )

    async def append(self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None:
        tree = await self.load_tree(conversation_id)
        entries: list[ConversationEntry] = []
        leaf_id = tree.leaf_id
        for message in messages:
            entry = MessageEntry(id=EntryId.new(), parent_id=leaf_id, created_at=datetime.now(UTC), message=message)
            entries.append(entry)
            leaf_id = entry.id
        self._grow(tree, entries)

    async def commit(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        history: tuple[AgentMessage, ...],
    ) -> None:
        await self.append(conversation_id, messages)
        tree = await self.load_tree(conversation_id)
        if tree.get_history(tree.leaf_id) == history:
            return

        self._grow(
            tree,
            [ContextEntry(id=EntryId.new(), parent_id=tree.leaf_id, created_at=datetime.now(UTC), history=history)],
        )

    def _grow(self, tree: ConversationTree, entries: list[ConversationEntry]) -> None:
        """Add children of the leaf. A deferred record of the old leaf stays pending at the new leaf."""
        if not entries:
            return

        conversation_id, leaf_id = tree.conversation_id, entries[-1].id
        self._trees[conversation_id] = tree.model_copy(
            update={'entries': (*tree.entries, *entries), 'leaf_id': leaf_id}
        )
        if (requests := self._deferred_requests.get((conversation_id, tree.leaf_id))) is not None:
            self._deferred_requests[conversation_id, leaf_id] = requests

    async def move_leaf(self, conversation_id: ConversationId, leaf_id: EntryId | None) -> None:
        tree = await self.load_tree(conversation_id)
        if leaf_id is not None and not tree.get_path(leaf_id):
            raise PersistenceError(f'Conversation entry {leaf_id} does not exist')

        self._trees[conversation_id] = tree.model_copy(update={'leaf_id': leaf_id})

    async def fork(
        self,
        conversation_id: ConversationId,
        entry_id: EntryId | None,
        *,
        new_conversation_id: ConversationId,
    ) -> None:
        tree = await self.load_tree(conversation_id)
        path = tree.get_path(entry_id)
        if entry_id is not None and not path:
            raise PersistenceError(f'Conversation entry {entry_id} does not exist')

        update = {'conversation_id': new_conversation_id}
        self._trees[new_conversation_id] = ConversationTree(
            conversation_id=new_conversation_id,
            leaf_id=entry_id,
            entries=tuple(
                entry.model_copy(update={'message': entry.message.model_copy(update=update)})
                if isinstance(entry, MessageEntry)
                else entry.model_copy(update={'history': tuple(m.model_copy(update=update) for m in entry.history)})
                for entry in path
            ),
            origin=ForkOrigin(conversation_id=conversation_id, entry_id=entry_id),
        )
        if (requests := self._deferred_requests.get((conversation_id, entry_id))) is not None:
            self._deferred_requests[new_conversation_id, entry_id] = requests

    async def append_entries(self, conversation_id: ConversationId, entries: Sequence[JournalEntry]) -> None:
        """Store the entries and the leaf at each run start, which the first entry of the run then replaces."""
        self._entries[conversation_id] = (*self._entries.get(conversation_id, ()), *entries)
        for entry in entries:
            if isinstance(entry, RunStartedEntry):
                self._run_anchors[entry.run_id] = await self._get_leaf(conversation_id)
                self._uncommitted_runs.add(entry.run_id)
            elif isinstance(entry, StepCommittedEntry):
                await self.append(conversation_id, entry.messages)
                if entry.run_id in self._uncommitted_runs:
                    self._uncommitted_runs.discard(entry.run_id)
                    self._run_anchors[entry.run_id] = self._trees[conversation_id].entries[-len(entry.messages)].id

    async def load_journal(self, conversation_id: ConversationId) -> ConversationJournal:
        tree = await self.load_tree(conversation_id)
        path = {entry.id for entry in tree.get_path(tree.leaf_id)}
        journal = ConversationJournal.from_entries(
            tree.get_history(tree.leaf_id), self._entries.get(conversation_id, ())
        )
        runs = tuple(
            run.model_copy(update={'on_path': self._run_anchors.get(run.run_id) in {None, *path}})
            for run in journal.runs
        )
        return journal.model_copy(update={'runs': runs})

    async def load_deferred_requests(self, conversation_id: ConversationId) -> DeferredToolRequests | None:
        return self._deferred_requests.get((conversation_id, await self._get_leaf(conversation_id)))

    async def save_deferred_requests(self, conversation_id: ConversationId, requests: DeferredToolRequests) -> None:
        self._deferred_requests[conversation_id, await self._get_leaf(conversation_id)] = requests

    async def clear_deferred_requests(self, conversation_id: ConversationId) -> None:
        self._deferred_requests.pop((conversation_id, await self._get_leaf(conversation_id)), None)

    async def _get_leaf(self, conversation_id: ConversationId) -> EntryId | None:
        return (await self.load_tree(conversation_id)).leaf_id
