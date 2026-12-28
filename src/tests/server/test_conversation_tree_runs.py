from datetime import UTC, datetime

import pytest

from ovid_core import InMemoryConversationStore
from ovid_core.journal import RunStartedEntry
from ovid_core.messages import AgentMessage, BinaryContent, TextContent, UserPromptPart
from ovid_core.runtime import ConversationId, RunId
from ovid_core.server import AgentRunRequest
from ovid_core.server.errors import _DuplicateRequestError
from ovid_core.tools import ToolEffect
from tests.server.server_helpers import build_registration
from tests.server.tree_helpers import (
    CONTEXT,
    TreeOnlyStore,
    build_prompt_request,
    build_tree_runtime,
    load_entry_ids,
    run,
)
from tests.support.deferred_consumer import RecordingTool, ScriptedModel, build_deferred_registration
from tests.support.partial_consumer import get_shape


class _EditTool(RecordingTool):
    id = 'edit'
    effect = ToolEffect(kind='workspace_write')


class _TodoTool(RecordingTool):
    id = 'todo'
    effect = ToolEffect(kind='workspace_write', replay='safe')


async def test_branch_moves_the_leaf_and_the_next_run_adds_a_second_child() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    await run(runtime, build_prompt_request('Second.', conversation_id))
    first_prompt, first_response, second_prompt, _ = await load_entry_ids(store, conversation_id)

    moved = await runtime.trees.branch('writer', conversation_id, first_response, CONTEXT)
    await run(runtime, build_prompt_request('Third.', conversation_id))
    drafted = await runtime.trees.branch('writer', conversation_id, second_prompt, CONTEXT)
    rooted = await runtime.trees.branch('writer', conversation_id, first_prompt, CONTEXT)
    unchanged = await runtime.trees.branch('writer', conversation_id, first_prompt, CONTEXT)

    tree = await store.load_tree(conversation_id)
    children = [entry.id for entry in tree.entries if entry.parent_id == first_response]
    assert (moved.leaf_id, moved.moved, moved.abandoned_workspace_tools) == (first_response, True, ())
    assert children[0] == second_prompt
    assert len(children) == 2
    assert (drafted.leaf_id, drafted.draft, drafted.moved) == (first_response, 'Second.', True)
    assert (rooted.leaf_id, rooted.draft) == (None, 'First.')
    assert not unchanged.moved
    assert await store.load(conversation_id) == ()


async def test_branch_to_the_first_response_keeps_the_third_run_only() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    await run(runtime, build_prompt_request('Second.', conversation_id))
    first_response = (await load_entry_ids(store, conversation_id))[1]

    await runtime.trees.branch('writer', conversation_id, first_response, CONTEXT)
    await run(runtime, build_prompt_request('Third.', conversation_id))

    assert [labels for _, _, labels in get_shape(await store.load(conversation_id))] == [
        ('user_prompt:First.',),
        ('text:Hello server',),
        ('user_prompt:Third.',),
        ('text:Hello server',),
    ]


async def test_a_client_request_id_of_an_abandoned_branch_stays_used() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    first_response = (await load_entry_ids(store, conversation_id))[1]
    await run(runtime, build_prompt_request('Second.', conversation_id, client_request_id='key-1'))

    await runtime.trees.branch('writer', conversation_id, first_response, CONTEXT)

    with pytest.raises(_DuplicateRequestError):
        await run(runtime, build_prompt_request('Again.', conversation_id, client_request_id='key-1'))


async def test_branch_first_closes_a_run_that_a_stopped_process_left_open() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    first_prompt = (await load_entry_ids(store, conversation_id))[0]
    stopped = RunId.new()
    await store.append_entries(conversation_id, (RunStartedEntry(run_id=stopped, at=datetime.now(UTC)),))

    await runtime.trees.branch('writer', conversation_id, first_prompt, CONTEXT)

    runs = (await store.load_journal(conversation_id)).runs
    assert [(run.run_id, run.outcome) for run in runs][-1] == (stopped, 'lost')
    assert (await store.load_tree(conversation_id)).leaf_id is None


async def test_fork_at_a_user_prompt_ends_with_the_prompt_and_a_resume_run_answers_it() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    await run(runtime, build_prompt_request('Second.', conversation_id))
    source = await store.load_tree(conversation_id)
    second_prompt = source.entries[2].id

    forked = await runtime.trees.fork('writer', conversation_id, second_prompt, CONTEXT)
    copied = await store.load(forked.conversation_id)
    await run(runtime, AgentRunRequest(resume=True, conversation_id=forked.conversation_id))

    labels = [labels for _, _, labels in get_shape(await store.load(forked.conversation_id))]
    assert (forked.leaf_id, forked.pending_prompt) == (second_prompt, True)
    assert [labels for _, _, labels in get_shape(copied)][-1] == ('user_prompt:Second.',)
    assert labels == [
        ('user_prompt:First.',),
        ('text:Hello server',),
        ('user_prompt:Second.',),
        ('text:Hello server',),
    ]
    assert await store.load_tree(conversation_id) == source


async def test_fork_at_a_response_copies_the_path_and_keeps_the_source() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    await run(runtime, build_prompt_request('Second.', conversation_id))
    source = await store.load_tree(conversation_id)

    forked = await runtime.trees.fork('writer', conversation_id, source.entries[1].id, CONTEXT)

    assert not forked.pending_prompt
    assert await store.load(forked.conversation_id) == tuple(
        message.model_copy(update={'conversation_id': forked.conversation_id})
        for message in source.get_history(source.entries[1].id)
    )
    assert await store.load_tree(conversation_id) == source


async def test_branch_reports_the_workspace_tools_of_the_abandoned_path_and_the_tree_marks_them() -> None:
    store = InMemoryConversationStore()
    model = ScriptedModel(('edit', {'value': 1}, 'c1'), ('todo', {'value': 2}, 'c2'))
    runtime = build_tree_runtime(await build_deferred_registration(model, (_EditTool(), _TodoTool())), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('Change.', conversation_id))
    first_prompt = (await load_entry_ids(store, conversation_id))[0]

    listing = await runtime.trees.get_tree('writer', conversation_id, CONTEXT)
    branched = await runtime.trees.branch('writer', conversation_id, first_prompt, CONTEXT)

    assert branched.abandoned_workspace_tools == ('edit',)
    assert [(entry.role, entry.workspace_change) for entry in listing.entries] == [
        ('request', False),
        ('response', True),
        ('request', False),
        ('response', False),
    ]
    assert listing.entries[1].preview == 'edit, todo'
    assert all(entry.on_path for entry in listing.entries)


async def test_the_preview_of_a_prompt_with_an_image_shows_only_its_text() -> None:
    store = InMemoryConversationStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    content = (TextContent(content='Describe @a.png'), BinaryContent(data='eA==', media_type='image/png'))
    await store.append(conversation_id, (AgentMessage(role='request', parts=(UserPromptPart(content=content),)),))

    listing = await runtime.trees.get_tree('writer', conversation_id, CONTEXT)

    assert [entry.preview for entry in listing.entries] == ['Describe @a.png']


async def test_a_store_without_a_journal_reports_no_workspace_facts() -> None:
    store = TreeOnlyStore()
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    first_prompt = (await store.load_tree(conversation_id)).entries[0].id

    listing = await runtime.trees.get_tree('writer', conversation_id, CONTEXT)
    branched = await runtime.trees.branch('writer', conversation_id, first_prompt, CONTEXT)

    assert branched.abandoned_workspace_tools is None
    assert [entry.workspace_change for entry in listing.entries] == [None, None]
