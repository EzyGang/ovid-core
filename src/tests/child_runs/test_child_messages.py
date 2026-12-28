import asyncio

import pytest
from pydantic_ai.messages import ModelMessage
from pytest_mock import MockerFixture

from ovid_core.child_runs import ChildMessagesCapability
from ovid_core.runtime import ConversationId
from ovid_core.server import ServerEventHub
from ovid_core.tools import ToolExecutionContext, ToolResult
from tests.child_runs.child_helpers import (
    Call,
    ChildModel,
    StepModel,
    build_background_task_call,
    build_child_agent,
    build_task_call,
    create_background_runs,
    get_child_conversation_id,
    get_new_prompts,
    get_tool_results,
    run_parent,
    wait_for_event,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import DangerTool, RecordingTool, ValueArguments
from tests.support.journal_consumer import TranscriptStore


class _HoldTool(RecordingTool):
    id = 'hold'

    def __init__(self) -> None:
        super().__init__()
        self.started, self.release = asyncio.Event(), asyncio.Event()

    async def execute(self, context: ToolExecutionContext[AgentDependencies], arguments: ValueArguments) -> ToolResult:
        self.started.set()
        await self.release.wait()
        return await super().execute(context, arguments)


def _build_send(to: ConversationId | str, message: str = 'Use the v2 API.', *, call_id: str = 's1') -> Call:
    return 'relay_send', {'to': str(to), 'message': message}, call_id


def _get_message_id(parent: StepModel, call_id: str = 's1') -> str:
    receipt = next(results[call_id] for request in parent.requests if call_id in (results := get_tool_results(request)))
    assert isinstance(receipt.content, dict)

    return str(receipt.content['message_id'])


def _format_text(message_id: str, content: str = 'Use the v2 API.') -> str:
    return (
        f'Message {message_id} from main:\n\n{content}\n\n'
        f'If an answer is necessary, call relay_send with to "main" and reply_to "{message_id}".'
    )


async def test_a_message_before_the_first_request_arrives_in_the_first_request() -> None:
    store, child, conversation_id = TranscriptStore(), ChildModel(holds=('a',)), ConversationId.new()
    hub = ServerEventHub()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    starts = [(build_task_call(prompt, call_id=prompt, background=True),) for prompt in 'ab']
    parent = StepModel(*starts, (_build_send(get_child_conversation_id(conversation_id, 'b')),))
    agent = await build_child_agent(parent, child, store, max_running=1, background=service)

    await run_parent(agent, store, conversation_id)
    child.holds['a'].set()
    for _ in 'ab':
        await wait_for_event(events, 'child_run.finished')

    _, waited = child.requests
    assert get_new_prompts(waited) == ['b', _format_text(_get_message_id(parent))]


async def test_a_message_during_a_tool_call_arrives_with_the_tool_result() -> None:
    store, tool, conversation_id = TranscriptStore(), _HoldTool(), ConversationId.new()
    child = ChildModel(('hold', {'value': 1}, 'c1'))
    hub = ServerEventHub()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    send = _build_send(get_child_conversation_id(conversation_id, 'b1'))
    parent = StepModel((build_background_task_call(),), (), (send,))
    agent = await build_child_agent(parent, child, store, child_tools=(tool,), timeout_seconds=None, background=service)

    await run_parent(agent, store, conversation_id)
    await tool.started.wait()
    await run_parent(agent, store, conversation_id)
    tool.release.set()
    await wait_for_event(events, 'child_run.finished')

    _, second = child.requests
    assert get_new_prompts(second) == [_format_text(_get_message_id(parent))]


async def test_messages_before_and_during_an_approval_arrive_after_the_answer(mocker: MockerFixture) -> None:
    store, conversation_id = TranscriptStore(), ConversationId.new()
    thinking, sent = asyncio.Event(), asyncio.Event()

    async def ask_for_approval(_: list[ModelMessage]) -> tuple[Call, ...]:
        thinking.set()
        await sent.wait()
        return (('danger', {'value': 1}, 'c1'),)

    child, child_id = StepModel(ask_for_approval), get_child_conversation_id(conversation_id, 'b1')
    parent = StepModel(
        (build_background_task_call(),),
        (),
        (_build_send(child_id, 'Early.', call_id='s1'),),
        (),
        (_build_send(child_id, 'Late.', call_id='s2'),),
    )
    hub, report = ServerEventHub(), mocker.AsyncMock(return_value='queued')
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    agent = await build_child_agent(parent, child, store, child_tools=(DangerTool(),), background=service)

    await run_parent(agent, store, conversation_id)
    await thinking.wait()
    await run_parent(agent, store, conversation_id)
    sent.set()
    await wait_for_event(events, 'child_run.deferred')
    await run_parent(agent, store, conversation_id)
    service.answer(conversation_id, child_id, approved=True)
    await wait_for_event(events, 'child_run.report_queued')

    early, late = _get_message_id(parent, 's1'), _get_message_id(parent, 's2')
    assert get_new_prompts(child.requests[1]) == [_format_text(early, 'Early.'), _format_text(late, 'Late.')]
    assert 'did not receive' not in report.await_args.args[1]


async def test_a_send_to_an_address_without_a_running_child_fails_with_the_way_to_continue() -> None:
    store, conversation_id, other_id = TranscriptStore(), ConversationId.new(), ConversationId.new()
    ended_id = get_child_conversation_id(conversation_id, 'b1')
    hub = ServerEventHub()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    addresses = (str(ended_id), 'unknown', 'main')
    sends = tuple(_build_send(to, call_id=to) for to in addresses)
    agent = await build_child_agent(
        parent := StepModel((build_background_task_call(),), (), sends, (), (_build_send(ended_id),)),
        ChildModel(),
        store,
        background=service,
    )

    await run_parent(agent, store, conversation_id)
    await wait_for_event(events, 'child_run.finished')
    await run_parent(agent, store, conversation_id)
    await run_parent(agent, store, other_id)

    results = get_tool_results(parent.requests[3])
    for to in addresses:
        assert results[to].outcome == 'failed'
        assert results[to].content == (
            f'Background task {to} does not run, so it did not get the message. '
            'To continue an ended task, call task with its ID as resume.'
        )


async def test_a_parent_cannot_reach_the_child_of_another_conversation() -> None:
    store, child, conversation_id = TranscriptStore(), ChildModel(stall=True), ConversationId.new()
    service = create_background_runs(store)
    parent = StepModel(
        (build_background_task_call(),), (), (_build_send(get_child_conversation_id(conversation_id, 'b1')),)
    )
    agent = await build_child_agent(parent, child, store, background=service)

    await run_parent(agent, store, conversation_id)
    await child.stalled.wait()
    await run_parent(agent, store, ConversationId.new())

    assert get_tool_results(parent.requests[-1])['s1'].outcome == 'failed'
    assert service.is_active(get_child_conversation_id(conversation_id, 'b1'))
    await service.aclose()


@pytest.mark.parametrize('waits_for_approval', [False, True])
async def test_the_report_of_a_cancelled_child_counts_the_messages_that_it_did_not_receive(
    mocker: MockerFixture, waits_for_approval: bool
) -> None:
    store, conversation_id = TranscriptStore(), ConversationId.new()
    child = ChildModel(('danger', {'value': 1}, 'c1')) if waits_for_approval else ChildModel(stall=True)
    child_id = get_child_conversation_id(conversation_id, 'b1')
    parent = StepModel((build_background_task_call(),), (), (_build_send(child_id),))
    hub, report = ServerEventHub(), mocker.AsyncMock(return_value='delivered')
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    agent = await build_child_agent(parent, child, store, child_tools=(DangerTool(),), background=service)

    await run_parent(agent, store, conversation_id)
    await (wait_for_event(events, 'child_run.deferred') if waits_for_approval else child.stalled.wait())
    await run_parent(agent, store, conversation_id)
    await service.cancel(conversation_id, child_id)

    report.assert_awaited_once_with(
        conversation_id,
        f'Background task {child_id} (explore) was cancelled. Messages from you that the task did not receive: 1.',
    )


async def test_a_child_that_continues_in_the_background_gets_messages_again() -> None:
    store, conversation_id = TranscriptStore(), ConversationId.new()
    child_id = get_child_conversation_id(conversation_id, 'b1')
    resumed, sent = asyncio.Event(), asyncio.Event()

    async def continue_work(_: list[ModelMessage]) -> tuple[Call, ...]:
        resumed.set()
        await sent.wait()
        return ()

    child = StepModel((), continue_work)
    resume = build_task_call('More.', call_id='b2', resume=str(child_id), background=True)
    parent = StepModel((build_background_task_call(),), (), (resume,), (), (_build_send(child_id),))
    hub = ServerEventHub()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    agent = await build_child_agent(parent, child, store, background=service)

    await run_parent(agent, store, conversation_id)
    await wait_for_event(events, 'child_run.finished')
    await run_parent(agent, store, conversation_id)
    await resumed.wait()
    await run_parent(agent, store, conversation_id)
    sent.set()
    await wait_for_event(events, 'child_run.finished')

    assert get_new_prompts(child.requests[-1]) == [_format_text(_get_message_id(parent))]


async def test_only_a_background_child_gets_the_message_tools() -> None:
    store, child = TranscriptStore(), ChildModel()
    hub = ServerEventHub()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    messages = ChildMessagesCapability[AgentDependencies](background=service)
    parent = StepModel((build_task_call(),), (build_background_task_call(),))
    agent = await build_child_agent(parent, child, store, child_capabilities=(messages,), background=service)

    await run_parent(agent, store, ConversationId.new())
    await wait_for_event(events, 'child_run.finished')

    assert child.tools == [[], ['relay_send', 'relay_wait']]
