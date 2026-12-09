from datetime import UTC, datetime

import pytest

from ovid_core import (
    ContextEntry,
    ConversationTreeStore,
    ForkOrigin,
    InMemoryConversationStore,
    PersistenceError,
    linear_tree,
    resolve_branch_target,
)
from ovid_core.journal import JournalEntry, RunEndedEntry, RunEndOutcome, RunStartedEntry, StepCommittedEntry
from ovid_core.messages import AgentMessage, TextPart, UserPromptPart
from ovid_core.recovery import restart_count
from ovid_core.runtime import ConversationId, EntryId, RunId
from ovid_core.tools.deferred import DeferredToolRequest, DeferredToolRequests
from tests.support.helpers import make_request_usage


def prompt(content: str, conversation_id: ConversationId | None = None) -> AgentMessage:
    return AgentMessage(role='request', parts=(UserPromptPart(content=content),), conversation_id=conversation_id)


def reply(content: str, conversation_id: ConversationId | None = None) -> AgentMessage:
    return AgentMessage(
        role='response',
        parts=(TextPart(content=content),),
        request_usage=make_request_usage(),
        conversation_id=conversation_id,
    )


def deferred(call_id: str) -> DeferredToolRequests:
    return DeferredToolRequests(
        calls=(DeferredToolRequest(tool_call_id=call_id, tool_name='ask', arguments={}, kind='question'),)
    )


async def run(
    store: InMemoryConversationStore,
    conversation_id: ConversationId,
    *messages: AgentMessage,
    outcome: RunEndOutcome | None,
) -> RunId:
    run_id = RunId.new()
    entries: list[JournalEntry] = [
        RunStartedEntry(run_id=run_id, at=datetime.now(UTC)),
        StepCommittedEntry(run_id=run_id, messages=messages),
    ]
    if outcome is not None:
        entries.append(RunEndedEntry(run_id=run_id, outcome=outcome))
    await store.append_entries(conversation_id, entries)
    return run_id


async def test_branch_to_the_first_response_then_a_third_run_adds_a_second_child() -> None:
    store = InMemoryConversationStore()
    conversation_id = ConversationId.new()
    await store.append(conversation_id, (prompt('one'), reply('a')))
    await store.append(conversation_id, (prompt('two'), reply('b')))
    first_answer = (await store.load_tree(conversation_id)).entries[1]

    await store.move_leaf(conversation_id, first_answer.id)
    await store.append(conversation_id, (prompt('three'), reply('c')))
    tree = await store.load_tree(conversation_id)

    assert isinstance(store, ConversationTreeStore)
    assert len([entry for entry in tree.entries if entry.parent_id == first_answer.id]) == 2
    assert await store.load(conversation_id) == (prompt('one'), reply('a'), prompt('three'), reply('c'))
    with pytest.raises(PersistenceError, match='does not exist'):
        await store.move_leaf(conversation_id, EntryId.new())
    await store.move_leaf(conversation_id, None)
    await store.append(conversation_id, (prompt('root'),))
    assert await store.load(conversation_id) == (prompt('root'),)


async def test_commit_adds_a_context_leaf_only_for_a_different_history() -> None:
    store = InMemoryConversationStore()
    conversation_id = ConversationId.new()
    await store.commit(conversation_id, (prompt('one'), reply('a')), (prompt('one'), reply('a')))
    before = (await store.load_tree(conversation_id)).leaf_id

    await store.commit(conversation_id, (prompt('two'),), (prompt('summary'), prompt('two')))
    tree = await store.load_tree(conversation_id)

    assert len(tree.entries) == 4
    assert isinstance(tree.entries[-1], ContextEntry)
    assert await store.load(conversation_id) == (prompt('summary'), prompt('two'))
    await store.move_leaf(conversation_id, before)
    assert await store.load(conversation_id) == (prompt('one'), reply('a'))


async def test_fork_copies_the_path_with_the_new_conversation_id_and_leaves_the_source_unchanged() -> None:
    store = InMemoryConversationStore()
    source = ConversationId.new()
    await store.commit(source, (prompt('one', source), reply('a', source)), (prompt('summary', source),))
    await store.append(source, (prompt('two', source),))
    await store.save_deferred_requests(source, deferred('c1'))
    before = await store.load_tree(source)
    leaf_id = before.leaf_id
    forked, empty = ConversationId.new(), ConversationId.new()

    await store.fork(source, leaf_id, new_conversation_id=forked)
    await store.fork(source, None, new_conversation_id=empty)
    tree = await store.load_tree(forked)

    assert await store.load_tree(source) == before
    assert [entry.id for entry in tree.entries] == [entry.id for entry in before.entries]
    assert tree.origin == ForkOrigin(conversation_id=source, entry_id=leaf_id)
    assert await store.load(forked) == (prompt('summary', forked), prompt('two', forked))
    assert await store.load_deferred_requests(forked) == deferred('c1')
    assert (await store.load_journal(forked)).runs == ()
    assert await store.load(empty) == ()
    assert await store.load_deferred_requests(empty) is None
    with pytest.raises(PersistenceError, match='does not exist'):
        await store.fork(source, EntryId.new(), new_conversation_id=ConversationId.new())


async def test_fork_at_a_user_prompt_ends_with_the_unanswered_prompt() -> None:
    store = InMemoryConversationStore()
    source = ConversationId.new()
    await store.append(source, (prompt('one'), reply('a'), prompt('two'), reply('b')))
    tree = await store.load_tree(source)
    target = resolve_branch_target(tree, tree.entries[2].id, 'fork')
    forked = ConversationId.new()

    await store.fork(source, target.leaf_id, new_conversation_id=forked)

    assert target.pending_prompt is True
    assert await store.load(forked) == (prompt('one', forked), reply('a', forked), prompt('two', forked))


async def test_deferred_records_follow_the_leaf_and_survive_a_branch_away_and_back() -> None:
    store = InMemoryConversationStore()
    conversation_id = ConversationId.new()
    await store.append(conversation_id, (prompt('one'), reply('a')))
    branch_point = (await store.load_tree(conversation_id)).leaf_id
    await store.append(conversation_id, (prompt('A'),))
    await store.save_deferred_requests(conversation_id, deferred('a1'))
    await store.commit(conversation_id, (reply('partial'),), (prompt('summary'),))
    branch_a = (await store.load_tree(conversation_id)).leaf_id
    carried = await store.load_deferred_requests(conversation_id)

    await store.move_leaf(conversation_id, branch_point)
    await store.append(conversation_id, (prompt('B'),))
    on_b = await store.load_deferred_requests(conversation_id)
    await store.clear_deferred_requests(conversation_id)
    await store.move_leaf(conversation_id, branch_a)

    assert on_b is None
    assert await store.load_deferred_requests(conversation_id) == deferred('a1')
    await store.clear_deferred_requests(conversation_id)
    assert await store.load_deferred_requests(conversation_id) is None
    assert carried == deferred('a1')


async def test_journal_runs_on_an_abandoned_branch_are_off_path_and_skip_the_restart_count() -> None:
    store = InMemoryConversationStore()
    conversation_id = ConversationId.new()
    first = await run(store, conversation_id, prompt('one'), reply('a'), outcome='completed')
    branch_point = (await store.load_tree(conversation_id)).leaf_id
    lost = await run(store, conversation_id, prompt('two'), outcome='lost')
    failed = await run(store, conversation_id, reply('b'), outcome='failed')
    await store.append_entries(conversation_id, (StepCommittedEntry(run_id=failed, messages=(prompt('more'),)),))

    assert restart_count(await store.load_journal(conversation_id)) == 2

    await store.move_leaf(conversation_id, branch_point)
    journal = await store.load_journal(conversation_id)
    assert {run.run_id: run.on_path for run in journal.runs} == {first: True, lost: False, failed: False}
    assert journal.messages == (prompt('one'), reply('a'))
    assert restart_count(journal) == 0

    await store.move_leaf(conversation_id, None)
    assert [run.on_path for run in (await store.load_journal(conversation_id)).runs] == [False, False, False]
    await run(store, conversation_id, prompt('again'), outcome=None)
    assert [run.on_path for run in (await store.load_journal(conversation_id)).runs] == [False, False, False, True]


async def test_linear_tree_loads_like_the_linear_history() -> None:
    conversation_id = ConversationId.new()
    messages = (prompt('one'), reply('a'), prompt('two'))
    store = InMemoryConversationStore()
    await store.append(conversation_id, messages)

    tree = linear_tree(conversation_id, messages)

    assert tree.history(tree.leaf_id) == await store.load(conversation_id) == messages
