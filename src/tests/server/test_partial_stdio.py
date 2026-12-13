from collections.abc import AsyncIterator, Callable

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls

from ovid_core import AgentRetryPolicy, AgentRunPolicy, AgentUsageLimits, InMemoryConversationStore
from ovid_core.persistence import ConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRunRequest, StdioCancelRequest, StdioRunRequest
from ovid_core.tools import ToolExecutionContext
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import RecordingTool, SafeTool
from tests.support.partial_consumer import (
    AppendOnlyStore,
    WaitingTool,
    build_boundary,
    build_registration,
    build_tool_call,
    count_returned_calls,
    find_unanswered_calls,
    get_failure,
    get_shape,
    open_stdio_session,
)


_CONVERSATION_ID = ConversationId.new()
_RAISE = AgentRunPolicy(retries=AgentRetryPolicy(tool_failures='raise'))


class BrokenTool(RecordingTool):
    id = 'broken'

    def defer(self, context: ToolExecutionContext[AgentDependencies]) -> None:
        del context
        raise RuntimeError('private tool detail')


def _build_run_request(request_id: str, prompt: str) -> StdioRunRequest:
    return StdioRunRequest(
        request_id=request_id,
        agent_id='writer',
        request=AgentRunRequest(prompt=prompt, conversation_id=_CONVERSATION_ID),
    )


@pytest.mark.parametrize('store_type', [InMemoryConversationStore, AppendOnlyStore])
async def test_stdio_persists_partial_when_tool_raises(store_type: Callable[[], ConversationStore]) -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        del messages, info
        yield build_tool_call('broken', 'c1')

    store = store_type()
    agent = await build_registration(stream, (BrokenTool(),), policy=_RAISE)

    frames = await open_stdio_session(agent, store, _build_run_request('r1', 'Break.'), 'r1')

    stored = await store.load(_CONVERSATION_ID)
    assert get_shape(stored) == [
        ('request', 'complete', ('user_prompt:Break.',)),
        ('response', 'complete', ('call:c1',)),
        ('request', 'interrupted', ()),
        build_boundary("failed: Tool 'broken' failed"),
    ]
    assert stored[-1].finish_reason == 'error'
    assert 'private' not in str(stored)
    assert get_failure(frames, 'r1') == ([True], 'server_failure')


async def test_stdio_persists_every_response_and_return_when_request_limit_is_reached() -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        del info
        yield build_tool_call('safe', f'c{count_returned_calls(messages)}')

    store = InMemoryConversationStore()
    policy = AgentRunPolicy(limits=AgentUsageLimits(requests=50))
    agent = await build_registration(stream, (SafeTool(),), policy=policy)

    frames = await open_stdio_session(agent, store, _build_run_request('r1', 'Loop.'), 'r1')

    stored = get_shape(await store.load(_CONVERSATION_ID))
    assert len(stored) == 102
    assert stored[0] == ('request', 'complete', ('user_prompt:Loop.',))
    assert stored[1:-1:2] == [('response', 'complete', (f'call:c{index}',)) for index in range(50)]
    assert stored[2:-1:2] == [('request', 'complete', (f'return:c{index}:success',)) for index in range(50)]
    assert stored[-1] == build_boundary('usage_limit: Agent usage limit exceeded')
    assert get_failure(frames, 'r1') == ([True], 'agent_run_failed')


async def test_stdio_persists_partial_on_context_overflow() -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        del info
        if count_returned_calls(messages):
            raise ModelHTTPError(400, 'partial', body={'error': {'code': 'context_length_exceeded'}})
        yield build_tool_call('safe', 'c1')

    store = InMemoryConversationStore()
    agent = await build_registration(stream, (SafeTool(),))

    frames = await open_stdio_session(agent, store, _build_run_request('r1', 'Read.'), 'r1')

    assert get_shape(await store.load(_CONVERSATION_ID)) == [
        ('request', 'complete', ('user_prompt:Read.',)),
        ('response', 'complete', ('call:c1',)),
        ('request', 'complete', ('return:c1:success',)),
        build_boundary('context_overflow: Model context window is full. Compact the conversation or start a new one'),
    ]
    assert get_failure(frames, 'r1') == ([True], 'context_window_exceeded')


async def test_stdio_cancel_during_tool_persists_interrupted_request() -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        del messages, info
        yield build_tool_call('wait', 'c1')

    store = InMemoryConversationStore()
    tool = WaitingTool()
    agent = await build_registration(stream, (tool,))
    cancel = StdioCancelRequest(request_id='cancel', target_request_id='r1')

    frames = await open_stdio_session(agent, store, _build_run_request('r1', 'Wait.'), tool.started, cancel, 'r1')

    assert get_shape(await store.load(_CONVERSATION_ID)) == [
        ('request', 'complete', ('user_prompt:Wait.',)),
        ('response', 'complete', ('call:c1',)),
        ('request', 'interrupted', ()),
        build_boundary('cancelled: Run cancelled'),
    ]
    assert get_failure(frames, 'r1') == ([True], 'run_cancelled')


async def test_stdio_eof_during_tool_persists_partial_and_next_run_closes_the_call() -> None:
    requests: list[list[ModelMessage]] = []

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        requests.append(messages)
        if len(requests) == 1:
            yield build_tool_call('wait', 'c1')
            return
        yield 'done'

    store = InMemoryConversationStore()
    tool = WaitingTool()
    agent = await build_registration(stream, (tool,))

    interrupted = await open_stdio_session(agent, store, _build_run_request('r1', 'Wait.'), tool.started)
    partial = await store.load(_CONVERSATION_ID)
    following = await open_stdio_session(agent, store, _build_run_request('r2', 'Again.'), 'r2')

    assert get_shape(partial) == [
        ('request', 'complete', ('user_prompt:Wait.',)),
        ('response', 'complete', ('call:c1',)),
        ('request', 'interrupted', ()),
        build_boundary('cancelled: Run cancelled'),
    ]
    assert get_failure(interrupted, 'r1') == ([True], 'run_cancelled')
    result = following[-1]['result']
    assert isinstance(result, dict)
    assert result['output'] == 'done'
    assert find_unanswered_calls(requests[-1]) == set()
    assert '[Run ended: cancelled: Run cancelled]' in str(requests[-1])
    assert get_shape(await store.load(_CONVERSATION_ID)) == [
        *get_shape(partial[:2]),
        ('request', 'interrupted', ('return:c1:interrupted',)),
        *get_shape(partial[3:]),
        ('request', 'complete', ('user_prompt:Again.',)),
        ('response', 'complete', ('text:done',)),
    ]
