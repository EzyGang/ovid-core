import asyncio

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage
from pytest_mock import MockerFixture

from ovid_core import OvidAgent
from ovid_core.child_runs import BackgroundChildRuns, ChildMessagesCapability
from ovid_core.child_runs.message_tools import ChildSendTool, ChildWaitTool, ParentSendTool
from ovid_core.relay import InMemoryRelayConnection
from ovid_core.reports import ReportDelivery
from ovid_core.runtime import ConversationId
from ovid_core.server import ServerEventHub
from tests.child_runs.child_helpers import (
    Call,
    StepModel,
    build_background_task_call,
    build_child_agent,
    create_background_runs,
    get_child_conversation_id,
    get_new_prompts,
    get_tool_results,
    run_parent,
    wait_for_event,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.journal_consumer import TranscriptStore


_WAIT: Call = ('relay_wait', {}, 'w1')


def _build_question(to: str = 'main') -> Call:
    return 'relay_send', {'to': to, 'message': 'Which port?'}, 'q1'


async def _build_agent(
    parent: StepModel, child: StepModel, store: TranscriptStore, service: BackgroundChildRuns
) -> OvidAgent[AgentDependencies, str]:
    messages = ChildMessagesCapability[AgentDependencies](background=service)

    return await build_child_agent(parent, child, store, child_capabilities=(messages,), background=service)


@pytest.mark.parametrize('delivery', ['dropped', None])
async def test_a_message_that_does_not_reach_the_parent_is_a_tool_failure(
    mocker: MockerFixture, delivery: ReportDelivery | None
) -> None:
    store, child, hub = TranscriptStore(), StepModel((_build_question(),)), ServerEventHub()
    report = None if delivery is None else mocker.AsyncMock(return_value=delivery)
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    agent = await _build_agent(StepModel((build_background_task_call(),)), child, store, service)

    await run_parent(agent, store, ConversationId.new())
    await wait_for_event(events, 'child_run.finished')

    failure = get_tool_results(child.requests[1])['q1']
    assert failure.outcome == 'failed'
    assert failure.content == (
        'Main did not get the message. Do not wait for an answer. '
        'Continue with your best judgment, and state the assumption in your report.'
    )


@pytest.mark.parametrize(
    ('call', 'outcome', 'text'),
    [
        (_build_question('other'), 'retried', 'Unknown address other. The only address is main.'),
        (('relay_wait', {'timeout_seconds': 601}, 'q1'), 'retried', 'less than or equal to 600'),
        (('relay_wait', {'timeout_seconds': None}, 'q1'), 'retried', 'timeout_seconds'),
        (('relay_wait', {'timeout_seconds': 0.01}, 'q1'), 'success', 'No message arrived. Continue with your best'),
    ],
)
async def test_a_child_call_without_a_message_tells_the_child_how_to_continue(
    call: tuple[str, dict[str, JsonValue], str], outcome: str, text: str
) -> None:
    store, child, hub = TranscriptStore(), StepModel((call,)), ServerEventHub()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    agent = await _build_agent(StepModel((build_background_task_call(),)), child, store, service)

    await run_parent(agent, store, ConversationId.new())
    await wait_for_event(events, 'child_run.finished')

    result = get_tool_results(child.requests[1])['q1']
    assert result.outcome == outcome
    assert text in str(result.content)


async def test_a_wait_after_the_answer_was_steered_returns_at_once(mocker: MockerFixture) -> None:
    store, conversation_id = TranscriptStore(), ConversationId.new()
    asked, answered = asyncio.Event(), asyncio.Event()

    async def wait_late(_: list[ModelMessage]) -> tuple[Call, ...]:
        asked.set()
        await answered.wait()
        return (_WAIT,)

    child = StepModel((_build_question(),), wait_late)
    child_id = str(get_child_conversation_id(conversation_id, 'b1'))
    answer: Call = ('relay_send', {'to': child_id, 'message': 'Port 8080.'}, 'a1')
    hub, report = ServerEventHub(), mocker.AsyncMock(return_value='delivered')
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    agent = await _build_agent(StepModel((build_background_task_call(),), (), (answer,)), child, store, service)

    await run_parent(agent, store, conversation_id)
    await asked.wait()
    await run_parent(agent, store, conversation_id)
    answered.set()
    await wait_for_event(events, 'child_run.finished')

    [prompt] = get_new_prompts(child.requests[2])
    result = get_tool_results(child.requests[2])['w1']
    assert result.content == 'A message from main arrived. It follows this result.'
    assert 'Port 8080.' in prompt


@pytest.mark.parametrize('stop', ['cancel', 'aclose'])
async def test_a_stop_ends_a_child_that_waits_for_an_answer(mocker: MockerFixture, stop: str) -> None:
    waiting, wait = asyncio.Event(), InMemoryRelayConnection.wait

    async def wait_and_tell(connection: InMemoryRelayConnection, timeout_seconds: float) -> None:
        waiting.set()
        await wait(connection, timeout_seconds=timeout_seconds)

    mocker.patch.object(InMemoryRelayConnection, 'wait', wait_and_tell)
    store, conversation_id = TranscriptStore(), ConversationId.new()
    child_id = get_child_conversation_id(conversation_id, 'b1')
    service = create_background_runs(store, report=mocker.AsyncMock(return_value='delivered'))
    child = StepModel((_build_question(), _WAIT))
    agent = await _build_agent(StepModel((build_background_task_call(),)), child, store, service)

    await run_parent(agent, store, conversation_id)
    await waiting.wait()
    async with asyncio.timeout(5):
        await (service.cancel(conversation_id, child_id) if stop == 'cancel' else service.aclose())

    assert [record.state for record in await service.list_records(conversation_id)] == ['cancelled']
    assert [run.outcome for run in (await store.load_journal(child_id)).runs] == ['cancelled']


def test_a_script_cannot_call_the_message_tools_and_the_wait_outlasts_its_longest_wait() -> None:
    assert not any(tool.scriptable for tool in (ParentSendTool, ChildSendTool, ChildWaitTool))
    assert not any(tool.approval.required for tool in (ParentSendTool, ChildSendTool, ChildWaitTool))
    assert ChildWaitTool.timeout_seconds > ChildWaitTool.args_type().timeout_seconds == 600
