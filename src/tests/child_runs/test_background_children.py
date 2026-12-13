import asyncio

import pytest
from pytest_mock import MockerFixture

from ovid_core.child_runs import BackgroundChildFinished, ChildRunMetadata, ChildRunProgress, ChildRunStarted
from ovid_core.runtime import ConversationId
from tests.child_runs.child_helpers import (
    Call,
    ChildModel,
    StepModel,
    background_runs,
    background_task,
    child_agent,
    child_conversation,
    last_metadata,
    last_return,
    next_event,
    run_parent,
    tool_results,
)
from tests.support.deferred_consumer import SafeTool
from tests.support.journal_consumer import TranscriptStore


async def test_background_task_returns_at_once_and_the_parent_run_continues(mocker: MockerFixture) -> None:
    store, child, parent = TranscriptStore(), ChildModel(stall=True), StepModel((background_task(),))
    report = mocker.AsyncMock(return_value='queued')
    service = background_runs(store, report=report)
    events = service.subscribe()
    agent = await child_agent(parent, child, store, background=service)
    conversation_id = ConversationId.new()

    run = await run_parent(agent, store, conversation_id)
    await child.stalled.wait()

    child_id = child_conversation(conversation_id, 'b1')
    [started] = run.child_events
    metadata = last_metadata(parent)
    assert run.result is not None and run.result.output == 'done'
    assert (started.event, ChildRunStarted.model_validate(started.payload).background) == ('child_run.started', True)
    assert last_return(parent).content == f'Started background task {child_id} (explore).'
    assert (metadata.outcome, metadata.background, metadata.child_conversation_id) == ('started', True, child_id)
    assert child.tools == [[]]
    assert service.is_active(child_id)

    assert await service.cancel_all(conversation_id) == 1
    await service.aclose()
    finished = BackgroundChildFinished.model_validate((await next_event(events, 'child_run.finished')).payload)
    assert (finished.outcome, finished.output, finished.child_conversation_id) == ('cancelled', 'child ', child_id)
    assert [run.outcome for run in (await store.load_journal(child_id)).runs] == ['cancelled']
    assert [record.state for record in await service.records(conversation_id)] == ['cancelled']
    assert [event async for event in events] == []
    report.assert_awaited_once_with(conversation_id, f'Background task {child_id} (explore) was cancelled.')


async def test_ended_child_sends_one_report_and_collect_returns_its_full_output(mocker: MockerFixture) -> None:
    store, child = TranscriptStore(), ChildModel(('safe', {'value': 1}, 'c1'), answer='x' * 5_000)
    conversation_id = ConversationId.new()
    child_id = child_conversation(conversation_id, 'b1')
    collect: Call = ('task_collect', {'id': str(child_id), 'wait_seconds': 5}, 'c1')
    parent = StepModel((background_task(),), (collect,))
    report = mocker.AsyncMock(return_value='queued')
    service = background_runs(store, report=report)
    events = service.subscribe()
    agent = await child_agent(parent, child, store, child_tools=(SafeTool(),), background=service)

    await run_parent(agent, store, conversation_id)

    collected = last_return(parent)
    progress = ChildRunProgress.model_validate((await next_event(events, 'child_run.progress')).payload)
    queued = await next_event(events, 'child_run.report_queued')
    [(parent_id, text)] = [call.args for call in report.await_args_list]
    [record] = await service.records(conversation_id)
    assert collected.content == f'child {"x" * 5_000}'
    assert ChildRunMetadata.model_validate(collected.metadata).outcome == 'completed'
    assert (progress.tool_calls, progress.last_tool, progress.state) == (1, 'safe', 'running')
    assert (queued.conversation_id, queued.payload) == (conversation_id, {'child_conversation_id': str(child_id)})
    assert parent_id == conversation_id
    assert text.startswith(f'Background task {child_id} (explore) ended: completed after ')
    assert text.endswith('The output has 5006 characters. Call task_collect with this ID for the rest.')
    assert (record.state, record.tool_calls, record.last_tool) == ('completed', 1, 'safe')
    assert record.ended_at is not None


async def test_status_collect_and_cancel_tools_see_only_the_children_of_the_conversation() -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    conversation_id = ConversationId.new()
    child_id = str(child_conversation(conversation_id, 'b1'))
    parent = StepModel(
        (background_task(),),
        (
            ('task_collect', {'id': child_id}, 'c1'),
            ('task_status', {}, 'c2'),
            ('task_status', {'ids': ['other']}, 'c3'),
        ),
        (('task_cancel', {'id': child_id}, 'c4'),),
        (('task_cancel', {'id': child_id}, 'c5'),),
    )
    service = background_runs(store)
    agent = await child_agent(parent, child, store, background=service)

    await run_parent(agent, store, conversation_id)

    [first, second, third, fourth] = [tool_results(request) for request in parent.requests[1:5]]
    assert str(first['b1'].content).startswith('Started background task')
    assert str(second['c1'].content).startswith(f'{child_id} explore running, ')
    assert second['c1'].content == second['c2'].content
    assert second['c3'].outcome == 'retried'
    assert f'Unknown background tasks: other. Use one of: {child_id}' in str(second['c3'].content)
    assert third['c4'].content == f'Cancelled background task {child_id}.'
    assert str(fourth['c5'].content).startswith(f'{child_id} explore cancelled, ')
    assert await service.cancel(ConversationId.new()) is False


async def test_a_start_above_max_background_or_after_close_gets_a_tool_failure(mocker: MockerFixture) -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    calls = tuple(background_task(f'b{index}') for index in range(5))
    parent = StepModel(calls, (), (background_task('b6'),))
    report = mocker.AsyncMock(return_value='queued')
    service = background_runs(store, max_background=4, report=report)
    agent = await child_agent(parent, child, store, background=service)
    conversation_id = ConversationId.new()

    await run_parent(agent, store, conversation_id)
    await service.aclose()
    await run_parent(agent, store, ConversationId.new())

    started, closed = tool_results(parent.requests[1]), tool_results(parent.requests[-1])
    [failure] = [part for part in started.values() if part.outcome == 'failed']
    assert 'has 4 active background tasks, the limit' in str(failure.content)
    assert (closed['b6'].outcome, 'Background tasks are closed.' in str(closed['b6'].content)) == ('failed', True)
    assert [record.state for record in await service.records(conversation_id)] == ['cancelled'] * 4
    report.assert_not_awaited()


async def test_a_single_cancel_of_the_parent_run_leaves_the_background_child_running() -> None:
    store, child, hold = TranscriptStore(), ChildModel(stall=True), asyncio.Event()
    service = background_runs(store)
    agent = await child_agent(StepModel((background_task(),), hold), child, store, background=service)
    conversation_id = ConversationId.new()
    child_id = child_conversation(conversation_id, 'b1')
    running = asyncio.create_task(run_parent(agent, store, conversation_id))
    await child.stalled.wait()

    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert service.is_active(child_id)
    assert await service.cancel(child_id) is True
    assert not service.is_active(child_id)
    assert [run.outcome for run in (await store.load_journal(child_id)).runs] == ['cancelled']
