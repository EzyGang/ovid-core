import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import cast

import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls

from ovid_core.agents import AgentStream
from ovid_core.messages import AgentMessage
from ovid_core.runtime import AgentEvent, DeferredRunResult
from ovid_core.runtime.events import ToolCallEvent, UsageUpdateEvent
from ovid_core.tools import ToolCallApproved
from ovid_core.usage import RequestUsage, Usage
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import DangerTool, SafeTool, ScriptedModel, build_deferred_agent
from tests.support.partial_consumer import WaitingTool, build_registration, build_tool_call, count_returned_calls


def _get_updates(events: Sequence[AgentEvent]) -> list[UsageUpdateEvent]:
    return [event for event in events if isinstance(event, UsageUpdateEvent)]


def _get_request_usage(messages: Sequence[AgentMessage]) -> list[RequestUsage]:
    return [message.request_usage for message in messages if message.request_usage is not None]


async def test_each_response_reports_the_run_total_before_its_tool_call_and_the_end_reports_it_once() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        returned = count_returned_calls(messages)
        yield build_tool_call('safe', f'c{returned}') if returned < 2 else 'Done.'

    agent = (await build_registration(respond, (SafeTool(),))).agent

    async with agent.stream('Go.', deps=AgentDependencies(prefix='p')) as stream:
        events = [event async for event in stream]

    updates, requests = _get_updates(events), _get_request_usage(stream.result.messages)
    assert [event.kind for event in events if event.kind in ('usage_update', 'tool_call', 'run_completed')] == [
        'usage_update',
        'tool_call',
        'usage_update',
        'tool_call',
        'usage_update',
        'usage_update',
        'run_completed',
    ]
    assert [event.is_final for event in updates] == [False, False, False, True]
    assert [event.request_usage for event in updates] == [*requests, requests[-1]]
    totals = [Usage.from_requests(requests[: count + 1], tool_calls=count) for count in range(3)]
    assert [event.usage for event in updates] == [*totals, stream.result.usage]
    assert 0 < totals[0].input_tokens < totals[1].input_tokens < totals[2].input_tokens
    assert stream.result.usage == totals[2]


async def test_a_cancelled_run_reports_each_finished_response_and_no_final_total() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        yield build_tool_call('wait', 'c2') if count_returned_calls(messages) else build_tool_call('safe', 'c1')

    agent = (await build_registration(respond, (SafeTool(), WaitingTool()))).agent
    events: list[AgentEvent] = []
    streams: list[AgentStream[str]] = []

    async def run_until_the_waiting_call() -> None:
        async with agent.stream('Go.', deps=AgentDependencies(prefix='p')) as stream:
            streams.append(stream)
            async for event in stream:
                events.append(event)
                if isinstance(event, ToolCallEvent) and event.tool_name == 'wait':
                    cast(asyncio.Task[None], asyncio.current_task()).cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(run_until_the_waiting_call())

    partial = streams[0].get_partial()
    assert partial is not None
    updates = _get_updates(events)
    assert [(event.usage.request_count, event.is_final) for event in updates] == [(1, False), (2, False)]
    assert updates[-1].usage.total_tokens == partial.usage.total_tokens > updates[0].usage.total_tokens


async def test_a_run_that_continues_after_an_approval_reports_only_its_own_usage() -> None:
    agent = await build_deferred_agent(ScriptedModel(('danger', {'value': 1}, 'c1')), (DangerTool(),))
    deps = AgentDependencies(prefix='p')

    async with agent.stream('Delete.', deps=deps) as stream:
        paused_events = [event async for event in stream]
    paused = stream.result
    assert isinstance(paused, DeferredRunResult)
    async with agent.stream(
        resume=paused.requests.resume({'c1': ToolCallApproved()}), deps=deps, messages=paused.history
    ) as stream:
        continued_events = [event async for event in stream]

    for events, result in ((paused_events, paused), (continued_events, stream.result)):
        updates = _get_updates(events)
        assert [event.is_final for event in updates] == [False, True]
        assert [event.usage for event in updates] == [result.usage, result.usage]
        assert result.usage.request_count == 1
        assert {event.run_id for event in updates} == {result.run_id}
