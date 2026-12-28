from pytest_mock import MockerFixture

from ovid_core.child_runs import ChildReportQueued
from ovid_core.runtime import ConversationId
from ovid_core.server import ServerEventHub
from tests.child_runs.child_helpers import (
    Call,
    ChildModel,
    StepModel,
    build_background_task_call,
    build_child_agent,
    build_task_call,
    create_background_runs,
    get_child_conversation_id,
    get_tool_results,
    run_parent,
    wait_for_event,
)
from tests.support.deferred_consumer import DangerTool
from tests.support.journal_consumer import TranscriptStore


def _build_calls(*prompts: str) -> tuple[Call, ...]:
    return tuple(build_task_call(prompt, call_id=prompt, background=True) for prompt in prompts)


async def test_children_of_one_response_send_one_joined_report_and_the_tools_show_a_held_child(
    mocker: MockerFixture,
) -> None:
    store, child, conversation_id = TranscriptStore(), ChildModel(holds=('a', 'b', 'c')), ConversationId.new()
    a, b, c = (get_child_conversation_id(conversation_id, prompt) for prompt in 'abc')
    tools: tuple[Call, ...] = (('task_status', {}, 's1'), ('task_collect', {'id': str(b)}, 's2'))
    parent = StepModel(_build_calls('a', 'b', 'c'), (), tools)
    report, hub = mocker.AsyncMock(return_value='queued'), ServerEventHub()
    service = create_background_runs(store, events=hub, report=report)
    events = hub.subscribe()
    agent = await build_child_agent(parent, child, store, background=service)

    await run_parent(agent, store, conversation_id)
    child.holds['b'].set()
    await wait_for_event(events, 'child_run.finished')
    await run_parent(agent, store, conversation_id)
    held = get_tool_results(parent.requests[-1])
    report.assert_not_awaited()
    for prompt in 'ca':
        child.holds[prompt].set()
        await wait_for_event(events, 'child_run.finished')
    queued = await wait_for_event(events, 'child_run.report_queued')
    await service.aclose()
    hub.close()

    [(_, text)] = [call.args for call in report.await_args_list]
    assert f'{b} explore completed, ' in str(held['s1'].content)
    assert f'{a} explore running, ' in str(held['s1'].content)
    assert held['s2'].content == 'child answer'
    assert text.startswith(f'3 background tasks started together have ended.\n\nBackground task {a} (explore) ended:')
    assert text.index(str(a)) < text.index(str(b)) < text.index(str(c))
    assert queued.payload == {'child_conversation_id': str(a)}
    assert 'child_run.report_queued' not in [event.event async for event in events]


async def test_children_of_two_responses_send_two_reports_when_the_sibling_wait_ends(mocker: MockerFixture) -> None:
    store, child, conversation_id = TranscriptStore(), ChildModel(holds=('a', 'b')), ConversationId.new()
    report, hub = mocker.AsyncMock(return_value='queued'), ServerEventHub()
    service = create_background_runs(store, events=hub, report=report, sibling_wait_seconds=0.01)
    events = hub.subscribe()
    agent = await build_child_agent(StepModel(_build_calls('a'), _build_calls('b')), child, store, background=service)

    await run_parent(agent, store, conversation_id)
    child.holds['a'].set()
    first = await wait_for_event(events, 'child_run.report_queued')
    child.holds['b'].set()
    second = await wait_for_event(events, 'child_run.report_queued')

    ids = [get_child_conversation_id(conversation_id, prompt) for prompt in 'ab']
    texts = [call.args[1] for call in report.await_args_list]
    assert [ChildReportQueued.model_validate(event.payload).child_conversation_id for event in (first, second)] == ids
    assert [text.split(' ended: ')[0] for text in texts] == [f'Background task {key} (explore)' for key in ids]


async def test_a_deferred_child_does_not_hold_the_reports_of_its_ended_siblings(mocker: MockerFixture) -> None:
    store, child, conversation_id = TranscriptStore(), ChildModel(('danger', {'value': 1}, 'c1')), ConversationId.new()
    calls = tuple(build_background_task_call(f'b{index}') for index in range(3))
    report, hub = mocker.AsyncMock(return_value='queued'), ServerEventHub()
    service = create_background_runs(store, events=hub, report=report)
    events = hub.subscribe()
    agent = await build_child_agent(StepModel(calls), child, store, child_tools=(DangerTool(),), background=service)
    waiting, first, second = (get_child_conversation_id(conversation_id, f'b{index}') for index in range(3))

    await run_parent(agent, store, conversation_id)
    for _ in calls:
        await wait_for_event(events, 'child_run.deferred')
    service.answer(conversation_id, first, approved=True)
    service.answer(conversation_id, second, approved=True)
    await wait_for_event(events, 'child_run.report_queued')
    service.answer(conversation_id, waiting, approved=True)
    await wait_for_event(events, 'child_run.report_queued')

    joined, alone = [call.args[1] for call in report.await_args_list]
    assert joined.startswith(f'2 background tasks started together have ended.\n\nBackground task {first} (explore)')
    assert f'Background task {second} (explore) ended: completed' in joined
    assert alone.startswith(f'Background task {waiting} (explore) ended: completed')


async def test_aclose_sends_no_held_report_and_ends_the_sibling_wait_without_an_event(mocker: MockerFixture) -> None:
    store, child, conversation_id = TranscriptStore(), ChildModel(holds=('a', 'b', 'c')), ConversationId.new()
    report, hub = mocker.AsyncMock(return_value='queued'), ServerEventHub()
    service = create_background_runs(store, events=hub, report=report)
    events = hub.subscribe()
    parent = StepModel(_build_calls('a', 'b'), _build_calls('c'))
    agent = await build_child_agent(parent, child, store, background=service)

    await run_parent(agent, store, conversation_id)
    for prompt in 'ac':
        child.holds[prompt].set()
        await wait_for_event(events, 'child_run.finished')
    await service.aclose()
    hub.close()

    [(_, text)] = [call.args for call in report.await_args_list]
    assert text.startswith(f'Background task {get_child_conversation_id(conversation_id, "c")} (explore) ended:')
    assert 'child_run.report_queued' not in [event.event async for event in events]
