import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls

from ovid_core.runtime import ConversationId
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.server import ServerEventHub
from tests.child_runs.child_helpers import (
    StepModel,
    build_background_task_call,
    build_child_agent,
    create_background_runs,
    get_child_conversation_id,
    run_parent,
)
from tests.support.deferred_consumer import DangerTool, SafeTool
from tests.support.journal_consumer import TranscriptStore


class _RawArgumentsModel(StepModel):
    """Call one tool with the raw argument strings of each step."""

    def __init__(self, tool_name: str, *steps: tuple[str, ...]) -> None:
        super().__init__()
        self.tool_name = tool_name
        self.arguments = list(steps)

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del messages, info
        if not self.arguments:
            yield 'done'
            return

        yield {
            index: DeltaToolCall(
                name=self.tool_name, json_args=arguments, tool_call_id=f'c{len(self.arguments)}-{index}'
            )
            for index, arguments in enumerate(self.arguments.pop(0))
        }


async def _run_child(child: StepModel, tool: SafeTool | DangerTool) -> list[tuple[str, list[dict[str, Any]]]]:
    """Return the name and the `recent_calls` of each progress and finished event."""
    store, hub, conversation_id = TranscriptStore(), ServerEventHub(), ConversationId.new()
    service, events = create_background_runs(store, events=hub), hub.subscribe()
    parent = StepModel((build_background_task_call(),))
    agent = await build_child_agent(parent, child, store, child_tools=(tool,), background=service)

    await run_parent(agent, store, conversation_id)
    received: list[tuple[str, list[dict[str, Any]]]] = []
    async with asyncio.timeout(10):
        async for event in events:
            assert isinstance(event, CapabilityEvent)
            if event.event == 'child_run.deferred':
                child_id = get_child_conversation_id(conversation_id, 'b1')
                service.answer(conversation_id, child_id, approved=True)
            elif event.event in ('child_run.progress', 'child_run.finished'):
                received.append((event.event, event.payload['recent_calls']))
            if event.event == 'child_run.finished':
                break
    await service.aclose()

    return received


async def test_background_events_carry_each_tool_call_one_time_with_short_arguments() -> None:
    long = {'value': 2, 'edits': [{'text': 'x' * 500}]}
    child = _RawArgumentsModel('safe', ('{"value": 1}', json.dumps(long)), ('{"value": ', '[3]'), ('{"value": 4}',))

    events = await _run_child(child, SafeTool())

    assert [name for name, _ in events] == ['child_run.progress', 'child_run.finished']
    assert [call for _, calls in events for call in calls] == [
        {'tool_name': 'safe', 'arguments': arguments}
        for arguments in ({'value': 1}, {'value': 2, 'edits': [{'text': 'x' * 200}]}, {}, {}, {'value': 4})
    ]


async def test_an_approved_call_of_a_background_child_arrives_one_time() -> None:
    events = await _run_child(_RawArgumentsModel('danger', ('{"value": 1}',)), DangerTool())

    assert [call for _, calls in events for call in calls] == [{'tool_name': 'danger', 'arguments': {'value': 1}}]
