import asyncio
from collections.abc import AsyncIterator

import pytest
from pydantic_ai.messages import ModelMessage
from pytest_mock import MockerFixture

from ovid_core.child_runs import BackgroundChildRuns, ChildMessagesCapability
from ovid_core.reports import ReportDelivery
from ovid_core.runtime import ConversationId
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.server import ApplicationEvent, ServerEventHub
from tests.child_runs.child_helpers import (
    Call,
    StepModel,
    build_background_task_call,
    build_child_agent,
    create_background_runs,
    get_child_conversation_id,
    run_parent,
    wait_for_event,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.journal_consumer import TranscriptStore


async def _collect_until(
    events: AsyncIterator[CapabilityEvent | ApplicationEvent], name: str
) -> dict[str, CapabilityEvent]:
    """Return the last event of each name, in the order of the first event of each name."""
    received: dict[str, CapabilityEvent] = {}
    async for event in events:
        assert isinstance(event, CapabilityEvent)
        received[event.event] = event
        if event.event == name:
            break

    return received


async def test_each_accepted_message_has_one_event_with_its_complete_text_in_both_directions(
    mocker: MockerFixture,
) -> None:
    store, conversation_id, answered = TranscriptStore(), ConversationId.new(), asyncio.Event()
    child_id = str(get_child_conversation_id(conversation_id, 'b1'))
    findings, answer = 'FINDINGS\n' + 'x' * 5_000, {'to': child_id, 'message': 'Port 8080.', 'reply_to': ''}

    async def end(_: list[ModelMessage]) -> tuple[Call, ...]:
        await answered.wait()
        return ()

    async def reply(_: list[ModelMessage]) -> tuple[Call, ...]:
        return (('relay_send', answer, 'a1'),)

    child = StepModel((('relay_send', {'to': 'main', 'message': findings}, 'q1'),), end)
    hub, report = ServerEventHub(), mocker.AsyncMock(return_value='queued')
    service = create_background_runs(store, events=hub, report=report, sibling_wait_seconds=0.01)
    events = hub.subscribe()
    agent = await build_child_agent(
        StepModel((build_background_task_call(),), (), reply),
        child,
        store,
        child_capabilities=(ChildMessagesCapability[AgentDependencies](background=service),),
        background=service,
    )

    async with asyncio.timeout(10):
        await run_parent(agent, store, conversation_id)
        queued = await _collect_until(events, 'child_run.report_queued')
        question = queued['child_run.message'].payload
        answer['reply_to'] = question['message_id']
        await run_parent(agent, store, conversation_id)
        answered.set()
        reply_event = await wait_for_event(events, 'child_run.message')
        ended = await _collect_until(events, 'child_run.finished')

    assert question == {
        'child_conversation_id': child_id,
        'message_id': question['message_id'],
        'sender': child_id,
        'recipient': 'main',
        'text': findings,
        'reply_to': None,
    }
    assert f'Message {question["message_id"]} from ' in report.await_args_list[0].args[1]
    assert [name for name in queued if name != 'child_run.progress'] == ['child_run.message', 'child_run.report_queued']
    assert reply_event.payload == {
        'child_conversation_id': child_id,
        'message_id': reply_event.payload['message_id'],
        'sender': 'main',
        'recipient': child_id,
        'text': 'Port 8080.',
        'reply_to': question['message_id'],
    }
    assert 'child_run.message' not in ended
    assert (reply_event.conversation_id, reply_event.tool_call_id) == (conversation_id, 'b1')


@pytest.mark.parametrize(('to', 'delivery'), [('main', 'dropped'), ('main', None), ('other', 'delivered')])
async def test_a_message_that_no_agent_accepts_has_no_event(
    mocker: MockerFixture, to: str, delivery: ReportDelivery | None
) -> None:
    store, conversation_id, hub = TranscriptStore(), ConversationId.new(), ServerEventHub()
    report = None if delivery is None else mocker.AsyncMock(return_value=delivery)
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    late: Call = (
        'relay_send',
        {'to': str(get_child_conversation_id(conversation_id, 'b1')), 'message': 'Too late.'},
        's1',
    )
    agent = await build_child_agent(
        StepModel((build_background_task_call(),), (), (late,)),
        StepModel((('relay_send', {'to': to, 'message': 'Which port?'}, 'q1'),)),
        store,
        child_capabilities=(ChildMessagesCapability[AgentDependencies](background=service),),
        background=service,
    )

    async with asyncio.timeout(10):
        await run_parent(agent, store, conversation_id)
        first = await _collect_until(events, 'child_run.finished')
        await run_parent(agent, store, conversation_id)
        hub.close()
        rest = await _collect_until(events, '')

    assert 'child_run.message' not in first | rest


async def test_the_events_redact_a_secret_before_the_cut_and_the_models_get_the_original_text(
    mocker: MockerFixture,
) -> None:
    store, conversation_id, hub = TranscriptStore(), ConversationId.new(), ServerEventHub()
    report, text = mocker.AsyncMock(return_value='delivered'), 'x' * 195 + 'top-secret'
    service = BackgroundChildRuns(
        history_store=store,
        store_for=lambda _: store,
        events=hub,
        report=report,
        shutdown_grace_seconds=1,
        redact=lambda text: text.replace('top-secret', '[]'),
    )
    events = hub.subscribe()
    agent = await build_child_agent(
        StepModel((build_background_task_call(),)),
        StepModel((('relay_send', {'to': 'main', 'message': text}, 'q1'),)),
        store,
        child_capabilities=(ChildMessagesCapability[AgentDependencies](background=service),),
        background=service,
    )

    async with asyncio.timeout(10):
        await run_parent(agent, store, conversation_id)
        received = await _collect_until(events, 'child_run.finished')

    assert received['child_run.message'].payload['text'] == 'x' * 195 + '[]'
    calls = [call for event in received.values() for call in event.payload.get('recent_calls', ())]
    assert [call['arguments']['message'] for call in calls] == ['x' * 195 + '[]']
    assert text in report.await_args_list[0].args[1]
