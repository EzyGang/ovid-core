import json
from collections.abc import AsyncIterator

from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, DeltaThinkingPart, DeltaToolCall, FunctionModel

from ovid_core import AgentDefinition
from ovid_core.routing import ModelRef
from ovid_core.runtime.events import CapabilityEvent, ThinkingDeltaEvent, ToolProgressEvent
from ovid_core.server import (
    AgentRegistration,
    AgentRunRequest,
    AuthorizationResult,
    RequestContext,
    StdioEventResponse,
    StdioRunRequest,
    allow_parent_process,
    create_stdio_server,
)
from tests.support.agent_helpers import create_agent_factory
from tests.support.progress_consumer import BuildTool, BuildToolset
from tests.support.stdio_frames import feed_server


async def _respond(
    messages: list[ModelMessage], info: AgentInfo
) -> AsyncIterator[str | dict[int, DeltaThinkingPart | DeltaToolCall]]:
    del info
    if any(isinstance(message, ModelResponse) for message in messages):
        yield 'Built.'
        return
    yield {0: DeltaThinkingPart(content='Build first.')}
    yield {1: DeltaToolCall(name='build', json_args=json.dumps({'target': 'app'}), tool_call_id='call-1')}


async def _build_dependencies(_: RequestContext, __: AuthorizationResult) -> None:
    return None


async def _collect_frames() -> list[dict[str, JsonValue]]:
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        toolsets=(BuildToolset(BuildTool()),),
    )
    agent = await create_agent_factory({'primary': FunctionModel(stream_function=_respond)}).build(definition)
    registration = AgentRegistration(id='builder', description='Build.', agent=agent, dependencies=_build_dependencies)
    server = create_stdio_server(agents=(registration,), authorize=allow_parent_process)
    request = StdioRunRequest(request_id='r1', agent_id='builder', request=AgentRunRequest(prompt='Build.'))

    return await feed_server(server, request, 'r1')


async def test_stdio_frames_carry_thinking_progress_and_capability_events_that_decode_again() -> None:
    frames = [frame for frame in await _collect_frames() if frame['type'] == 'event']

    responses = [StdioEventResponse.model_validate(frame) for frame in frames]
    events = [response.event for response in responses]
    assert [event.kind for event in events] == [
        'run_started',
        'model_request_started',
        'thinking_delta',
        'usage_update',
        'tool_call',
        'tool_progress',
        'capability_event',
        'tool_progress',
        'tool_result',
        'model_request_started',
        'text_delta',
        'usage_update',
        'usage_update',
        'run_completed',
    ]
    assert [type(events[index]) for index in (2, 5, 7)] == [ThinkingDeltaEvent, ToolProgressEvent, ToolProgressEvent]
    assert isinstance(events[6], CapabilityEvent)
    assert [response.model_dump(mode='json') for response in responses] == frames
