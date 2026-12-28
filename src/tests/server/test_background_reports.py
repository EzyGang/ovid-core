import asyncio

from pytest_mock import MockerFixture

from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    build_background_task_call,
    build_task_call,
    get_child_conversation_id,
    get_new_prompts,
    wait_for_event,
)
from tests.server.report_server import ReportServer, is_report_queued


async def test_a_child_that_ends_during_the_parent_run_reaches_the_model_in_the_same_run() -> None:
    delivered = asyncio.Event()
    async with (
        asyncio.timeout(10),
        ReportServer(StepModel((build_background_task_call(),), delivered), ChildModel()) as stdio,
    ):
        finished = wait_for_event(stdio.events.subscribe(), 'child_run.finished')
        stdio.send_prompt('r1')
        await finished
        delivered.set()
        await stdio.reply('r1', 'run_result')

    [report] = get_new_prompts(stdio.parent.requests[-1])
    assert report.startswith('Background task ')
    assert not stdio.queued_reports


async def test_a_child_that_ends_while_idle_queues_its_report_for_a_continue_pending_run() -> None:
    child = ChildModel(stall=True)
    async with asyncio.timeout(10), ReportServer(StepModel((build_background_task_call(),)), child) as stdio:
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        child.release.set()
        queued = await stdio.wait_for_frame(is_report_queued)
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')
        stdio.continue_pending('r3')
        empty = await stdio.reply('r3', 'error')

    [report] = get_new_prompts(stdio.parent.requests[-1])
    assert (queued['request_id'], queued['event']['conversation_id']) == (None, str(stdio.conversation_id))
    assert report.startswith('Background task ') and report.endswith('child answer')
    assert empty['error']['code'] == 'nothing_pending'


async def test_two_reports_that_queue_close_together_emit_one_event_and_one_continue_pending_run_takes_both() -> None:
    child = ChildModel(holds=('a', 'b'))
    calls = [(build_task_call(prompt, call_id=prompt, background=True),) for prompt in 'ab']
    async with asyncio.timeout(10), ReportServer(StepModel(*calls), child) as stdio:
        a, b = (get_child_conversation_id(stdio.conversation_id, prompt) for prompt in 'ab')
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        child.holds['a'].set()
        await stdio.wait_for_frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.finished')
        child.holds['b'].set()
        await stdio.wait_for_frame(is_report_queued)
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')

    [report] = get_new_prompts(stdio.parent.requests[-1])
    assert [event['payload'] for event in stdio.queued_reports] == [{'child_conversation_id': str(b)}]
    assert report.startswith(f'Background task {a} (explore) ended:')
    assert f'\n\nBackground task {b} (explore) ended:' in report


async def test_a_group_cancelled_while_idle_leaves_one_note_for_the_next_prompt_and_starts_no_run() -> None:
    child = ChildModel(stall=True)
    calls = (build_background_task_call('b1'), build_background_task_call('b2'))
    async with asyncio.timeout(10), ReportServer(StepModel(calls), child) as stdio:
        first, second = (get_child_conversation_id(stdio.conversation_id, call_id) for call_id in ('b1', 'b2'))
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        await child.stalled.wait()
        await stdio.service.cancel_all(stdio.conversation_id)
        stdio.send_prompt('r2')
        await stdio.reply('r2', 'run_result')

    note = (
        f'2 background tasks started together have ended.\n\nBackground task {first} (explore) was cancelled.'
        f'\n\nBackground task {second} (explore) was cancelled.'
    )
    assert get_new_prompts(stdio.parent.requests[-1]) == [note, 'Go.']
    assert not stdio.queued_reports


async def test_a_child_cancelled_during_the_parent_run_reaches_the_model_with_follow_up() -> None:
    hold, child = asyncio.Event(), ChildModel(stall=True)
    async with asyncio.timeout(10), ReportServer(StepModel((build_background_task_call(),), hold), child) as stdio:
        child_id = get_child_conversation_id(stdio.conversation_id, 'b1')
        stdio.send_prompt('r1')
        await child.stalled.wait()
        await stdio.service.cancel(stdio.conversation_id, child_id)
        hold.set()
        await stdio.reply('r1', 'run_result')

    assert get_new_prompts(stdio.parent.requests[-1]) == [f'Background task {child_id} (explore) was cancelled.']
    assert not stdio.queued_reports


async def test_a_second_report_source_queues_a_report_for_a_continue_pending_run(mocker: MockerFixture) -> None:
    source = mocker.Mock()
    async with asyncio.timeout(10), ReportServer(StepModel(), ChildModel(), source) as stdio:
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        [report] = source.bind_report.call_args.args
        assert await report(stdio.conversation_id, 'Job ended.') == 'queued'
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')

    assert get_new_prompts(stdio.parent.requests[-1]) == ['Job ended.']
