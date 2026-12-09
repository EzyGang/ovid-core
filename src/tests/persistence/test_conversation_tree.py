from datetime import UTC, datetime
from uuid import uuid5

import pytest

from ovid_core import (
    BranchTarget,
    ContextEntry,
    ConversationTree,
    MessageEntry,
    PersistenceError,
    linear_tree,
    resolve_branch_target,
)
from ovid_core.journal import JournalToolCall
from ovid_core.messages import AgentMessage, TextContent, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from ovid_core.persistence import workspace_tool_names
from ovid_core.runtime import ConversationId, EntryId, RunId
from ovid_core.tools import ToolEffect
from tests.support.helpers import make_request_usage


_NOW = datetime.now(UTC)


def prompt(content: str) -> AgentMessage:
    return AgentMessage(role='request', parts=(UserPromptPart(content=content),))


def reply(*parts: TextPart | ToolCallPart) -> AgentMessage:
    return AgentMessage(role='response', parts=parts, request_usage=make_request_usage())


def results(*call_ids: str) -> AgentMessage:
    return AgentMessage(
        role='request',
        parts=tuple(ToolReturnPart(tool_name='edit', content='ok', tool_call_id=call_id) for call_id in call_ids),
    )


def entry(message: AgentMessage, parent: MessageEntry | ContextEntry | None) -> MessageEntry:
    return MessageEntry(
        id=EntryId.new(), parent_id=None if parent is None else parent.id, created_at=_NOW, message=message
    )


def tree(leaf: MessageEntry | ContextEntry | None, *entries: MessageEntry | ContextEntry) -> ConversationTree:
    return ConversationTree(
        conversation_id=ConversationId.new(), leaf_id=None if leaf is None else leaf.id, entries=entries
    )


def test_path_and_history_use_the_last_context_entry_and_stop_at_cycles_and_missing_parents() -> None:
    first = entry(prompt('one'), None)
    answer = entry(reply(TextPart(content='a')), first)
    context = ContextEntry(id=EntryId.new(), parent_id=answer.id, created_at=_NOW, history=(prompt('summary'),))
    second = entry(prompt('two'), context)
    orphan = MessageEntry(id=EntryId.new(), parent_id=EntryId.new(), created_at=_NOW, message=prompt('orphan'))
    loop = MessageEntry(id=EntryId.new(), parent_id=None, created_at=_NOW, message=prompt('loop'))
    loop = loop.model_copy(update={'parent_id': loop.id})
    conversation = tree(second, first, answer, context, second, orphan, loop)

    assert conversation.path(second.id) == (first, answer, context, second)
    assert conversation.history(second.id) == (prompt('summary'), prompt('two'))
    assert conversation.history(answer.id) == (first.message, answer.message)
    assert conversation.path(orphan.id) == (orphan,)
    assert conversation.path(loop.id) == (loop,)
    assert conversation.path(None) == conversation.path(EntryId.new()) == ()
    assert conversation.abandoned(answer.id) == (context, second)
    assert conversation.abandoned(None) == (first, answer, context, second)


def test_prompt_branch_selects_the_parent_with_a_draft_and_fork_selects_the_prompt() -> None:
    first = entry(prompt('one'), None)
    answer = entry(reply(TextPart(content='a')), first)
    rich = entry(
        AgentMessage(
            role='request',
            parts=(UserPromptPart(content='two'), UserPromptPart(content=(TextContent(content='file'),))),
        ),
        answer,
    )
    media = entry(AgentMessage(role='request', parts=(UserPromptPart(content=(TextContent(content='x'),)),)), answer)
    conversation = tree(rich, first, answer, rich, media)

    assert resolve_branch_target(conversation, rich.id, 'branch') == BranchTarget(
        leaf_id=answer.id, draft='two', moved=True
    )
    assert resolve_branch_target(conversation, first.id, 'branch').leaf_id is None
    assert resolve_branch_target(conversation, media.id, 'branch').draft is None
    assert resolve_branch_target(conversation, rich.id, 'fork') == BranchTarget(
        leaf_id=rich.id, moved=True, pending_prompt=True
    )
    assert resolve_branch_target(tree(answer, first, answer, rich), rich.id, 'branch').moved is False


def test_tool_call_response_selects_its_result_child_on_the_active_path_or_the_newest() -> None:
    first = entry(prompt('one'), None)
    calls = entry(reply(ToolCallPart(tool_name='edit', tool_call_id='c1')), first)
    old = entry(results('c1'), calls)
    new = entry(results('c1'), calls)
    other = entry(prompt('unrelated'), calls)
    lone = entry(reply(ToolCallPart(tool_name='edit', tool_call_id='c2')), first)
    context = ContextEntry(id=EntryId.new(), parent_id=first.id, created_at=_NOW, history=())

    assert resolve_branch_target(tree(old, first, calls, old, new, other), calls.id, 'branch') == BranchTarget(
        leaf_id=old.id, moved=False
    )
    assert resolve_branch_target(tree(first, first, calls, old, new, other), calls.id, 'branch').leaf_id == new.id
    assert resolve_branch_target(tree(old, first, calls, old, new), calls.id, 'fork').moved is True
    assert resolve_branch_target(tree(first, first, lone), lone.id, 'branch').leaf_id == lone.id
    assert resolve_branch_target(tree(context, first, context), context.id, 'branch').moved is False
    assert resolve_branch_target(tree(first, first, context), context.id, 'fork').leaf_id == context.id
    with pytest.raises(PersistenceError, match='does not exist'):
        resolve_branch_target(tree(first, first), EntryId.new(), 'branch')


def test_linear_tree_keeps_stable_ids_and_adds_a_context_leaf_for_a_different_history() -> None:
    conversation_id = ConversationId.new()
    messages = (prompt('one'), reply(TextPart(content='a')))

    plain = linear_tree(conversation_id, messages)
    same = linear_tree(conversation_id, messages, history=messages)
    compacted = linear_tree(conversation_id, messages, history=(prompt('summary'),))

    assert [item.id for item in plain.entries] == [
        EntryId(root=uuid5(conversation_id.root, f'entry-{index}')) for index in range(2)
    ]
    assert plain.history(plain.leaf_id) == same.history(same.leaf_id) == messages
    assert linear_tree(conversation_id, ()).leaf_id is None
    assert isinstance(compacted.entries[-1], ContextEntry)
    assert compacted.history(compacted.leaf_id) == (prompt('summary'),)
    assert compacted.history(plain.leaf_id) == messages


def test_workspace_rule_counts_unsafe_external_and_workspace_write_calls_that_ran() -> None:
    effects = {
        'edit': ToolEffect(kind='workspace_write', replay='unsafe'),
        'bash': ToolEffect(kind='external', replay='unsafe'),
        'todo': ToolEffect(kind='workspace_write', replay='safe'),
        'read': ToolEffect(kind='read', replay='unsafe'),
        'ask': ToolEffect(kind='external', replay='unsafe'),
    }
    tool_calls = tuple(
        JournalToolCall(
            run_id=RunId.new(),
            tool_call_id=name,
            tool_name=name,
            arguments={},
            effect=effect,
            started_at=_NOW,
            status='deferred' if name == 'ask' else 'completed',
        )
        for name, effect in effects.items()
    )
    calls = entry(reply(*(ToolCallPart(tool_name=name, tool_call_id=name) for name in (*effects, 'unknown'))), None)
    context = ContextEntry(id=EntryId.new(), parent_id=None, created_at=_NOW, history=(calls.message,))

    assert workspace_tool_names((context, calls), tool_calls) == ('edit', 'bash')
    assert workspace_tool_names((calls,), ()) == ()
