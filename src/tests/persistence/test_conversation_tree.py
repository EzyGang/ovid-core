from datetime import UTC, datetime
from uuid import uuid5

import pytest

from ovid_core import (
    BranchTarget,
    ContextEntry,
    ConversationTree,
    MessageEntry,
    PersistenceError,
    build_linear_tree,
    resolve_branch_target,
)
from ovid_core.journal import JournalToolCall
from ovid_core.messages import (
    AgentMessage,
    BinaryContent,
    TextContent,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.persistence import get_workspace_tool_names
from ovid_core.runtime import ConversationId, EntryId, RunId
from ovid_core.tools import ToolEffect
from tests.support.helpers import make_request_usage


_NOW = datetime.now(UTC)


def build_prompt(content: str) -> AgentMessage:
    return AgentMessage(role='request', parts=(UserPromptPart(content=content),))


def build_reply(*parts: TextPart | ToolCallPart) -> AgentMessage:
    return AgentMessage(role='response', parts=parts, request_usage=make_request_usage())


def build_results(*call_ids: str) -> AgentMessage:
    return AgentMessage(
        role='request',
        parts=tuple(ToolReturnPart(tool_name='edit', content='ok', tool_call_id=call_id) for call_id in call_ids),
    )


def build_entry(message: AgentMessage, parent: MessageEntry | ContextEntry | None) -> MessageEntry:
    return MessageEntry(
        id=EntryId.new(), parent_id=None if parent is None else parent.id, created_at=_NOW, message=message
    )


def build_tree(leaf: MessageEntry | ContextEntry | None, *entries: MessageEntry | ContextEntry) -> ConversationTree:
    return ConversationTree(
        conversation_id=ConversationId.new(), leaf_id=None if leaf is None else leaf.id, entries=entries
    )


def test_path_and_history_use_the_last_context_entry_and_stop_at_cycles_and_missing_parents() -> None:
    first = build_entry(build_prompt('one'), None)
    answer = build_entry(build_reply(TextPart(content='a')), first)
    context = ContextEntry(id=EntryId.new(), parent_id=answer.id, created_at=_NOW, history=(build_prompt('summary'),))
    second = build_entry(build_prompt('two'), context)
    orphan = MessageEntry(id=EntryId.new(), parent_id=EntryId.new(), created_at=_NOW, message=build_prompt('orphan'))
    loop = MessageEntry(id=EntryId.new(), parent_id=None, created_at=_NOW, message=build_prompt('loop'))
    loop = loop.model_copy(update={'parent_id': loop.id})
    conversation = build_tree(second, first, answer, context, second, orphan, loop)

    assert conversation.get_path(second.id) == (first, answer, context, second)
    assert conversation.get_history(second.id) == (build_prompt('summary'), build_prompt('two'))
    assert conversation.get_history(answer.id) == (first.message, answer.message)
    assert conversation.get_path(orphan.id) == (orphan,)
    assert conversation.get_path(loop.id) == (loop,)
    assert conversation.get_path(None) == conversation.get_path(EntryId.new()) == ()
    assert conversation.find_abandoned(answer.id) == (context, second)
    assert conversation.find_abandoned(None) == (first, answer, context, second)


def test_prompt_branch_selects_the_parent_with_a_draft_and_fork_selects_the_prompt() -> None:
    first = build_entry(build_prompt('one'), None)
    answer = build_entry(build_reply(TextPart(content='a')), first)
    image = BinaryContent(data='eA==', media_type='image/png')
    rich = build_entry(
        AgentMessage(
            role='request',
            parts=(
                UserPromptPart(content='two'),
                UserPromptPart(content=(TextContent(content='see'), image, TextContent(content='@a.png'))),
                UserPromptPart(content=(image,)),
            ),
        ),
        answer,
    )
    media = build_entry(AgentMessage(role='request', parts=(UserPromptPart(content=(image,)),)), answer)
    conversation = build_tree(rich, first, answer, rich, media)

    assert resolve_branch_target(conversation, rich.id, 'branch') == BranchTarget(
        leaf_id=answer.id, draft='two\nsee\n@a.png', moved=True
    )
    assert resolve_branch_target(conversation, first.id, 'branch').leaf_id is None
    assert resolve_branch_target(conversation, media.id, 'branch').draft is None
    assert resolve_branch_target(conversation, rich.id, 'fork') == BranchTarget(
        leaf_id=rich.id, moved=True, pending_prompt=True
    )
    assert resolve_branch_target(build_tree(answer, first, answer, rich), rich.id, 'branch').moved is False


def test_tool_call_response_selects_its_result_child_on_the_active_path_or_the_newest() -> None:
    first = build_entry(build_prompt('one'), None)
    calls = build_entry(build_reply(ToolCallPart(tool_name='edit', tool_call_id='c1')), first)
    old = build_entry(build_results('c1'), calls)
    new = build_entry(build_results('c1'), calls)
    other = build_entry(build_prompt('unrelated'), calls)
    lone = build_entry(build_reply(ToolCallPart(tool_name='edit', tool_call_id='c2')), first)
    context = ContextEntry(id=EntryId.new(), parent_id=first.id, created_at=_NOW, history=())

    assert resolve_branch_target(build_tree(old, first, calls, old, new, other), calls.id, 'branch') == BranchTarget(
        leaf_id=old.id, moved=False
    )
    assert resolve_branch_target(build_tree(first, first, calls, old, new, other), calls.id, 'branch').leaf_id == new.id
    assert resolve_branch_target(build_tree(old, first, calls, old, new), calls.id, 'fork').moved is True
    assert resolve_branch_target(build_tree(first, first, lone), lone.id, 'branch').leaf_id == lone.id
    assert resolve_branch_target(build_tree(context, first, context), context.id, 'branch').moved is False
    assert resolve_branch_target(build_tree(first, first, context), context.id, 'fork').leaf_id == context.id
    with pytest.raises(PersistenceError, match='does not exist'):
        resolve_branch_target(build_tree(first, first), EntryId.new(), 'branch')


def test_linear_tree_keeps_stable_ids_and_adds_a_context_leaf_for_a_different_history() -> None:
    conversation_id = ConversationId.new()
    messages = (build_prompt('one'), build_reply(TextPart(content='a')))

    plain = build_linear_tree(conversation_id, messages)
    same = build_linear_tree(conversation_id, messages, history=messages)
    compacted = build_linear_tree(conversation_id, messages, history=(build_prompt('summary'),))

    assert [item.id for item in plain.entries] == [
        EntryId(root=uuid5(conversation_id.root, f'entry-{index}')) for index in range(2)
    ]
    assert plain.get_history(plain.leaf_id) == same.get_history(same.leaf_id) == messages
    assert build_linear_tree(conversation_id, ()).leaf_id is None
    assert isinstance(compacted.entries[-1], ContextEntry)
    assert compacted.get_history(compacted.leaf_id) == (build_prompt('summary'),)
    assert compacted.get_history(plain.leaf_id) == messages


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
    calls = build_entry(
        build_reply(*(ToolCallPart(tool_name=name, tool_call_id=name) for name in (*effects, 'unknown'))), None
    )
    context = ContextEntry(id=EntryId.new(), parent_id=None, created_at=_NOW, history=(calls.message,))

    assert get_workspace_tool_names((context, calls), tool_calls) == ('edit', 'bash')
    assert get_workspace_tool_names((calls,), ()) == ()
