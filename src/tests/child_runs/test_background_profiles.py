import asyncio

import pytest
from pytest_mock import MockerFixture

from ovid_core.child_runs import BackgroundChildFinished, BackgroundChildRuns, ChildProfile
from ovid_core.errors import PersistenceError
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime import ConversationId
from ovid_core.server import ServerEventHub
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    build_background_task_call,
    build_child_agent,
    create_background_runs,
    get_child_conversation_id,
    run_parent,
    wait_for_event,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import DangerTool
from tests.support.journal_consumer import TranscriptStore


def _get_profile(service: BackgroundChildRuns, child_id: ConversationId) -> ChildProfile[AgentDependencies]:
    child = service.get_active_child(child_id)
    assert child is not None

    return child.run.profile


async def test_a_cancel_for_a_profile_leaves_the_children_of_other_builds_and_tells_its_reason(
    mocker: MockerFixture,
) -> None:
    store, hub, conversation_id = TranscriptStore(), ServerEventHub(), ConversationId.new()
    report = mocker.AsyncMock(return_value='queued')
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    for call_id in ('b1', 'b2'):
        child = ChildModel(stall=True)
        parent = StepModel((build_background_task_call(call_id),))
        await run_parent(
            await build_child_agent(parent, child, store, background=service), store, conversation_id, prompt=call_id
        )
        await child.stalled.wait()
    first, second = (get_child_conversation_id(conversation_id, call_id) for call_id in ('b1', 'b2'))

    cancelled = await service.cancel_for_profiles((_get_profile(service, first),), reason='The approvals changed.')

    finished = BackgroundChildFinished.model_validate((await wait_for_event(events, 'child_run.finished')).payload)
    assert (cancelled, service.is_active(first), service.is_active(second)) == (1, False, True)
    assert (finished.child_conversation_id, finished.outcome) == (first, 'cancelled')
    assert finished.reason == 'The approvals changed.'
    report.assert_awaited_once_with(
        conversation_id, f'Background task {first} (explore) was cancelled. The approvals changed.'
    )
    await service.aclose()


async def test_the_wait_for_a_profile_ends_after_a_child_that_waited_for_an_approval() -> None:
    store, hub, conversation_id = TranscriptStore(), ServerEventHub(), ConversationId.new()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    parent, child = StepModel((build_background_task_call(),)), ChildModel(('danger', {'value': 1}, 'c1'))
    agent = await build_child_agent(parent, child, store, child_tools=(DangerTool(),), background=service)
    await run_parent(agent, store, conversation_id)
    await wait_for_event(events, 'child_run.deferred')
    child_id = get_child_conversation_id(conversation_id, 'b1')
    profiles = (_get_profile(service, child_id),)

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0):
            await service.wait_for_profiles(profiles)
    waiting = asyncio.create_task(service.wait_for_profiles(profiles))
    service.answer(conversation_id, child_id, approved=True)
    await waiting

    assert [record.state for record in await service.list_records(conversation_id)] == ['completed']


async def test_the_report_and_the_event_of_a_failed_child_name_the_cause_without_secrets(
    mocker: MockerFixture,
) -> None:
    store, hub, conversation_id = TranscriptStore(), ServerEventHub(), ConversationId.new()
    report, child = mocker.AsyncMock(return_value='queued'), ChildModel()
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    mocker.patch.object(child, 'stream', side_effect=PersistenceError('The store top-secret is closed'))
    agent = await build_child_agent(
        StepModel((build_background_task_call(),)),
        child,
        store,
        background=service,
        redactor=SecretRedactor((('KEY', 'top-secret'),)),
    )

    await run_parent(agent, store, conversation_id)
    finished = BackgroundChildFinished.model_validate((await wait_for_event(events, 'child_run.finished')).payload)
    await wait_for_event(events, 'child_run.report_queued')

    assert (finished.outcome, finished.output) == ('failed', 'The store [secret: KEY] is closed')
    [(_, text)] = [call.args for call in report.await_args_list]
    assert text.endswith('\n\nThe store [secret: KEY] is closed')
