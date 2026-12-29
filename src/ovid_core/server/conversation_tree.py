from collections.abc import Awaitable, Callable, Collection
from typing import Any, Literal

from pydantic import JsonValue, ValidationError

from ovid_core.conversation_tree import (
    BranchTarget,
    ContextEntry,
    ConversationEntry,
    ConversationTree,
    find_workspace_changes,
    get_workspace_tool_names,
    resolve_branch_target,
)
from ovid_core.errors import PersistenceError
from ovid_core.identifiers import EntryId
from ovid_core.journal import JournalToolCall
from ovid_core.messages.media import get_prompt_text
from ovid_core.messages.models import TextPart, ToolCallPart, UserPromptPart
from ovid_core.persistence import ConversationJournalStore, ConversationStore, ConversationTreeStore
from ovid_core.redaction import SecretRedactor
from ovid_core.runs.history import _close_open_runs
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.active_runs import _ActiveRuns
from ovid_core.server.contracts import AgentRegistration, AuthorizationResult, RequestContext
from ovid_core.server.errors import (
    _ConversationTreeUnsupportedError,
    _EntryNotFoundError,
    _ForkCancelledError,
    _InvalidCommandArgumentsError,
)
from ovid_core.server.models import (
    ConversationBranchResponse,
    ConversationEntryArguments,
    ConversationForkResponse,
    ConversationTreeArguments,
    ConversationTreeItem,
    ConversationTreeResponse,
)
from ovid_core.server.sessions import _ServerSessions
from ovid_core.sessions.hooks import ForkDecision, ForkRequest, RunEnd


_TREE_COMMANDS = {
    'conversation-tree': 'List the entries of a conversation tree.',
    'conversation-branch': 'Move the active leaf of a conversation to an entry.',
    'conversation-fork': 'Copy the path to an entry into a new conversation.',
}


class _ConversationTrees:
    """Run the tree operations. A branch or a fork holds the conversation, so no run can use it at the same time."""

    def __init__(
        self,
        *,
        store: ConversationStore | None,
        runs: _ActiveRuns,
        sessions: _ServerSessions,
        authorized: Callable[[str, RequestContext], Awaitable[tuple[AgentRegistration[Any, Any], AuthorizationResult]]],
    ) -> None:
        self._store = store
        self._runs = runs
        self._sessions = sessions
        self._authorized = authorized

    async def run_command(self, command_id: str, arguments: JsonValue, context: RequestContext) -> JsonValue:
        try:
            if command_id == 'conversation-tree':
                tree_arguments = ConversationTreeArguments.model_validate(arguments)
                result = await self.get_tree(tree_arguments.agent_id, tree_arguments.conversation_id, context)
                return result.model_dump(mode='json')
            entry_arguments = ConversationEntryArguments.model_validate(arguments)
        except ValidationError as error:
            raise _InvalidCommandArgumentsError from error

        operation = self.branch if command_id == 'conversation-branch' else self.fork
        response = await operation(
            entry_arguments.agent_id, entry_arguments.conversation_id, entry_arguments.entry_id, context
        )

        return response.model_dump(mode='json')

    async def get_tree(
        self, agent_id: str, conversation_id: ConversationId, context: RequestContext
    ) -> ConversationTreeResponse:
        store = self._get_tree_store()
        registration, _ = await self._authorized(agent_id, context.with_conversation(conversation_id))

        tree = await store.load_tree(conversation_id)
        changing = None
        if isinstance(store, ConversationJournalStore):
            changing = find_workspace_changes((await store.load_journal(conversation_id)).tool_calls)
        on_path = {entry.id for entry in tree.get_path(tree.leaf_id)}
        redactor = registration.agent.redactor

        return ConversationTreeResponse(
            conversation_id=conversation_id,
            leaf_id=tree.leaf_id,
            origin=tree.origin,
            entries=tuple(
                _build_item(tree, entry, on_path=entry.id in on_path, changing=changing, redactor=redactor)
                for entry in tree.entries
            ),
        )

    async def branch(
        self, agent_id: str, conversation_id: ConversationId, entry_id: EntryId, context: RequestContext
    ) -> ConversationBranchResponse:
        store = self._get_tree_store()
        registration, _ = await self._authorized(agent_id, context.with_conversation(conversation_id))

        with self._runs.hold(conversation_id):
            tree, tool_calls = await self._open_tree(registration, store, conversation_id)
            target = _resolve_target(tree, entry_id, 'branch')
            abandoned = tree.find_abandoned(target.leaf_id)
            response = ConversationBranchResponse(
                leaf_id=target.leaf_id,
                draft=target.draft,
                moved=target.moved,
                abandoned_workspace_tools=None
                if tool_calls is None
                else get_workspace_tool_names(abandoned, tool_calls),
            )
            if not target.moved:
                return response

            async def move(_: ForkRequest) -> ConversationBranchResponse:
                await store.move_leaf(conversation_id, target.leaf_id)
                self._runs.drop_pending(conversation_id)
                return response

            request = ForkRequest(entry_id=target.leaf_id, mode='branch')
            history = tree.get_history(tree.leaf_id)
            result = await self._sessions.fork(registration, conversation_id, history, request, fork=move)
            return _unwrap_decision(result)

    async def fork(
        self, agent_id: str, conversation_id: ConversationId, entry_id: EntryId, context: RequestContext
    ) -> ConversationForkResponse:
        store = self._get_tree_store()
        registration, _ = await self._authorized(agent_id, context.with_conversation(conversation_id))

        with self._runs.hold(conversation_id):
            tree, _ = await self._open_tree(registration, store, conversation_id)
            target = _resolve_target(tree, entry_id, 'fork')
            response = ConversationForkResponse(
                conversation_id=ConversationId.new(), leaf_id=target.leaf_id, pending_prompt=target.pending_prompt
            )

            async def copy(_: ForkRequest) -> ConversationForkResponse:
                await self._authorized(agent_id, context.with_conversation(response.conversation_id))
                await store.fork(conversation_id, target.leaf_id, new_conversation_id=response.conversation_id)
                return response

            request = ForkRequest(entry_id=target.leaf_id, mode='fork')
            history = tree.get_history(tree.leaf_id)
            result = await self._sessions.fork(registration, conversation_id, history, request, fork=copy)
            return _unwrap_decision(result)

    def _get_tree_store(self) -> ConversationTreeStore:
        if not isinstance(self._store, ConversationTreeStore):
            raise _ConversationTreeUnsupportedError

        return self._store

    async def _open_tree(
        self, registration: AgentRegistration[Any, Any], store: ConversationTreeStore, conversation_id: ConversationId
    ) -> tuple[ConversationTree, tuple[JournalToolCall, ...] | None]:
        """Close the runs that a stopped process left open, then load the tree and the tool call intents."""
        if not isinstance(store, ConversationJournalStore):
            return await store.load_tree(conversation_id), None

        loaded = await store.load_journal(conversation_id)
        lost_runs = await _close_open_runs(store, conversation_id, loaded, replay_safe=False)
        tree = await store.load_tree(conversation_id)
        for run_id in lost_runs:
            end, history = RunEnd(run_id=run_id, outcome='lost'), tree.get_history(tree.leaf_id)
            await self._sessions.handle_run_end(registration, conversation_id, end, messages=history)

        return tree, loaded.tool_calls


def _resolve_target(tree: ConversationTree, entry_id: EntryId, mode: Literal['branch', 'fork']) -> BranchTarget:
    try:
        return resolve_branch_target(tree, entry_id, mode)
    except PersistenceError as error:
        raise _EntryNotFoundError from error


def _unwrap_decision[Response](result: Response | ForkDecision) -> Response:
    if isinstance(result, ForkDecision):
        raise _ForkCancelledError(result.reason)

    return result


def _build_item(
    tree: ConversationTree,
    entry: ConversationEntry,
    *,
    on_path: bool,
    changing: Collection[str] | None,
    redactor: SecretRedactor,
) -> ConversationTreeItem:
    message = None if isinstance(entry, ContextEntry) else entry.message
    parts = () if message is None else message.parts
    contents = [part.content for part in parts if isinstance(part, UserPromptPart)]
    prompts = [text for content in contents if (text := get_prompt_text(content))]
    texts = [part.content for part in parts if isinstance(part, TextPart)]
    calls = [part for part in parts if isinstance(part, ToolCallPart)]
    preview = '\n'.join(prompts or texts) or ', '.join(call.tool_name for call in calls)
    if isinstance(entry, ContextEntry):
        preview = 'Context compacted' if tree.is_compaction(entry) else 'Context changed'

    return ConversationTreeItem(
        id=entry.id,
        parent_id=entry.parent_id,
        kind=entry.kind,
        role=None if message is None else message.role,
        user_prompt=bool(contents),
        preview=redactor.redact(preview)[:200],
        created_at=entry.created_at,
        on_path=on_path,
        workspace_change=None if changing is None else any(call.tool_call_id in changing for call in calls),
    )
