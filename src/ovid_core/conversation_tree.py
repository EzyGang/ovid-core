from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import uuid5

from pydantic import Field

from ovid_core.errors import PersistenceError
from ovid_core.identifiers import ConversationId, EntryId
from ovid_core.journal import JournalToolCall
from ovid_core.messages.media import get_prompt_text
from ovid_core.messages.models import (
    AgentMessage,
    CompactionPart,
    MessagePart,
    OpaqueRequestPart,
    RetryPromptPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.models import BaseModel


class MessageEntry(BaseModel):
    kind: Literal['message'] = 'message'
    id: EntryId
    parent_id: EntryId | None
    created_at: datetime
    message: AgentMessage


class ContextEntry(BaseModel):
    kind: Literal['context'] = 'context'
    id: EntryId
    parent_id: EntryId | None
    created_at: datetime
    history: tuple[AgentMessage, ...]


ConversationEntry = Annotated[MessageEntry | ContextEntry, Field(discriminator='kind')]


class ForkOrigin(BaseModel):
    conversation_id: ConversationId
    entry_id: EntryId | None


class ConversationTree(BaseModel):
    """The entries of one conversation in append order, and the active leaf."""

    conversation_id: ConversationId
    leaf_id: EntryId | None
    entries: tuple[ConversationEntry, ...]
    origin: ForkOrigin | None = None

    def get_path(self, entry_id: EntryId | None) -> tuple[ConversationEntry, ...]:
        """Return the entries from the root to `entry_id`. An entry with a missing parent is a root."""
        by_id = {entry.id: entry for entry in self.entries}
        path: list[ConversationEntry] = []
        seen: set[EntryId] = set()
        while entry_id is not None and entry_id not in seen and (entry := by_id.get(entry_id)) is not None:
            seen.add(entry_id)
            path.append(entry)
            entry_id = entry.parent_id

        return tuple(reversed(path))

    def get_history(self, entry_id: EntryId | None) -> tuple[AgentMessage, ...]:
        """Return the history of the last context entry on the path, then the later messages."""
        history: list[AgentMessage] = []
        for entry in self.get_path(entry_id):
            if isinstance(entry, ContextEntry):
                history = list(entry.history)
            else:
                history.append(entry.message)

        return tuple(history)

    def find_abandoned(self, leaf_id: EntryId | None) -> tuple[ConversationEntry, ...]:
        """Return the entries of the active path after its common ancestor with the path to `leaf_id`."""
        kept = {entry.id for entry in self.get_path(leaf_id)}

        return tuple(entry for entry in self.get_path(self.leaf_id) if entry.id not in kept)

    def is_compaction(self, entry: ContextEntry) -> bool:
        """Tell whether the entry adds a summary. A resumed run or a pruning also replaces the history, without one."""
        earlier = next(
            (item for item in reversed(self.get_path(entry.parent_id)) if isinstance(item, ContextEntry)), None
        )
        known = _get_summaries(earlier.history) if earlier is not None else ()

        return any(summary not in known for summary in _get_summaries(entry.history))


class BranchTarget(BaseModel):
    leaf_id: EntryId | None
    draft: str | None = None
    moved: bool
    pending_prompt: bool = False


def resolve_branch_target(tree: ConversationTree, entry_id: EntryId, mode: Literal['branch', 'fork']) -> BranchTarget:
    """Return the leaf that a branch or a fork at `entry_id` selects."""
    entry = next((entry for entry in tree.entries if entry.id == entry_id), None)
    if entry is None:
        raise PersistenceError(f'Conversation entry {entry_id} does not exist')

    if isinstance(entry, ContextEntry):
        return BranchTarget(leaf_id=entry.id, moved=mode == 'fork' or entry.id != tree.leaf_id)

    has_prompt = any(isinstance(part, UserPromptPart) for part in entry.message.parts)
    if has_prompt and mode == 'fork':
        return BranchTarget(leaf_id=entry.id, moved=True, pending_prompt=True)
    if has_prompt:
        draft = get_prompt_draft(entry.message)
        return BranchTarget(leaf_id=entry.parent_id, draft=draft, moved=entry.parent_id != tree.leaf_id)

    leaf_id = _find_results_child(tree, entry)
    return BranchTarget(leaf_id=leaf_id, moved=mode == 'fork' or leaf_id != tree.leaf_id)


def build_linear_tree(
    conversation_id: ConversationId,
    messages: Sequence[AgentMessage],
    history: Sequence[AgentMessage] | None = None,
) -> ConversationTree:
    """Build the tree of a stored linear history with entry IDs that stay the same at each load."""
    now = datetime.now(UTC)
    entries: list[ConversationEntry] = []
    parent_id: EntryId | None = None
    for index, message in enumerate(messages):
        entry_id = EntryId(root=uuid5(conversation_id.root, f'entry-{index}'))
        entries.append(MessageEntry(id=entry_id, parent_id=parent_id, created_at=now, message=message))
        parent_id = entry_id
    if history is not None and tuple(history) != tuple(messages):
        entry_id = EntryId(root=uuid5(conversation_id.root, f'entry-{len(messages)}'))
        entries.append(ContextEntry(id=entry_id, parent_id=parent_id, created_at=now, history=tuple(history)))
        parent_id = entry_id

    return ConversationTree(conversation_id=conversation_id, leaf_id=parent_id, entries=tuple(entries))


def get_workspace_tool_names(
    entries: Sequence[ConversationEntry], tool_calls: Sequence[JournalToolCall]
) -> tuple[str, ...]:
    """Return the names of the tool calls in `entries` that changed the workspace."""
    changing = find_workspace_changes(tool_calls)

    return tuple(
        part.tool_name
        for entry in entries
        if isinstance(entry, MessageEntry)
        for part in entry.message.parts
        if isinstance(part, ToolCallPart) and part.tool_call_id in changing
    )


def find_workspace_changes(tool_calls: Sequence[JournalToolCall]) -> frozenset[str]:
    """Return the IDs of the calls that changed the workspace.

    A call changes the workspace when its intent has an effect other than `read` with an `unsafe` replay.
    A deferred call never ran, so it does not count.
    """
    return frozenset(
        call.tool_call_id
        for call in tool_calls
        if call.effect.kind != 'read' and call.effect.replay == 'unsafe' and call.status != 'deferred'
    )


def _find_results_child(tree: ConversationTree, entry: MessageEntry) -> EntryId:
    """Return the child request with the results of the tool calls of `entry`, or `entry` itself.

    The child on the active path wins over the newest child.
    """
    calls = {part.tool_call_id for part in entry.message.parts if isinstance(part, ToolCallPart)}
    children = [
        child.id
        for child in tree.entries
        if child.parent_id == entry.id
        and isinstance(child, MessageEntry)
        and any(
            isinstance(part, ToolReturnPart | RetryPromptPart) and part.tool_call_id in calls
            for part in child.message.parts
        )
    ]
    active = {path_entry.id for path_entry in tree.get_path(tree.leaf_id)}

    return next((child for child in children if child in active), children[-1] if children else entry.id)


def get_prompt_draft(message: AgentMessage) -> str | None:
    """Return the text of all prompt parts. Queued content is a part of its own before the prompt."""
    contents = (part.content for part in message.parts if isinstance(part, UserPromptPart))

    return '\n'.join(filter(None, map(get_prompt_text, contents))) or None


def _get_summaries(messages: Sequence[AgentMessage]) -> tuple[MessagePart, ...]:
    return tuple(
        part
        for message in messages
        for part in message.parts
        if isinstance(part, CompactionPart) or (isinstance(part, OpaqueRequestPart) and part.part_kind == 'compaction')
    )
