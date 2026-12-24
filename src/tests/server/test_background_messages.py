import asyncio
import re

import pytest
from pydantic_ai.messages import ModelMessage
from pytest_mock import MockerFixture

from ovid_core.relay import InMemoryRelayConnection, RelayMessage
from tests.child_runs.child_helpers import (
    Call,
    StepModel,
    build_background_task_call,
    get_child_conversation_id,
    get_new_prompts,
    get_tool_results,
)
from tests.server.report_server import ReportServer, is_report_queued


_QUESTION: Call = ('relay_send', {'to': 'main', 'message': 'Which port?'}, 'q1')
_WAIT: Call = ('relay_wait', {}, 'w1')


@pytest.fixture
def waiting(mocker: MockerFixture) -> asyncio.Event:
    """Set when the child waits for a message."""
    event, wait = asyncio.Event(), InMemoryRelayConnection.wait

    async def wait_and_tell(connection: InMemoryRelayConnection, timeout_seconds: float) -> RelayMessage | None:
        event.set()
        return await wait(connection, timeout_seconds=timeout_seconds)

    mocker.patch.object(InMemoryRelayConnection, 'wait', wait_and_tell)

    return event


def _get_question_id(prompt: str) -> str:
    match = re.match(r'Message (\S+) from background task (\S+) \(explore\):\n\nWhich port\?\n\n', prompt)
    assert match is not None
    message_id, child_id = match.groups()
    assert prompt.endswith(f'call relay_send with to "{child_id}" and reply_to "{message_id}".')

    return message_id


async def test_a_question_reaches_a_busy_parent_in_its_next_request_and_the_answer_ends_the_wait(
    waiting: asyncio.Event,
) -> None:
    questions: list[str] = []
    child_ended = asyncio.Event()

    async def work(_: list[ModelMessage]) -> tuple[Call, ...]:
        await waiting.wait()
        return (('task_status', {}, 's1'),)

    async def answer(messages: list[ModelMessage]) -> tuple[Call, ...]:
        [prompt] = get_new_prompts(messages)
        questions.append(_get_question_id(prompt))
        arguments = {'to': child_id, 'message': 'Port 8080.', 'reply_to': questions[0]}
        return (('relay_send', arguments, 'a1'),)

    child = StepModel((_QUESTION,), (_WAIT,))
    parent = StepModel((build_background_task_call(),), work, answer, child_ended)
    async with asyncio.timeout(10), ReportServer(parent, child) as stdio:
        child_id = str(get_child_conversation_id(stdio.conversation_id, 'b1'))
        stdio.send_prompt('r1')
        await stdio.wait_for_frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.finished')
        child_ended.set()
        await stdio.reply('r1', 'run_result')

    received = get_tool_results(child.requests[2])['w1'].content
    assert isinstance(received, dict)
    assert (received['content'], received['sender'], received['reply_to']) == ('Port 8080.', 'main', questions[0])
    assert not stdio.queued_reports


async def test_a_question_to_an_idle_parent_queues_one_report_and_a_continue_pending_run_answers_it(
    waiting: asyncio.Event,
) -> None:
    idle, child_ended = asyncio.Event(), asyncio.Event()

    async def ask(_: list[ModelMessage]) -> tuple[Call, ...]:
        await idle.wait()
        return (_QUESTION,)

    async def answer(messages: list[ModelMessage]) -> tuple[Call, ...]:
        [prompt] = get_new_prompts(messages)
        await waiting.wait()
        arguments = {'to': child_id, 'message': 'Port 8080.', 'reply_to': _get_question_id(prompt)}
        return (('relay_send', arguments, 'a1'),)

    child = StepModel(ask, (_WAIT,))
    parent = StepModel((build_background_task_call(),), (), answer, child_ended)
    async with asyncio.timeout(10), ReportServer(parent, child) as stdio:
        child_id = str(get_child_conversation_id(stdio.conversation_id, 'b1'))
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        idle.set()
        await stdio.wait_for_frame(is_report_queued)
        stdio.continue_pending('r2')
        await stdio.wait_for_frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.finished')
        child_ended.set()
        await stdio.reply('r2', 'run_result')

    received = get_tool_results(child.requests[2])['w1'].content
    assert isinstance(received, dict)
    assert received['content'] == 'Port 8080.'
    assert [event['payload'] for event in stdio.queued_reports] == [{'child_conversation_id': child_id}]
