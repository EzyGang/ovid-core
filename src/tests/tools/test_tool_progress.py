import asyncio
import json
from collections.abc import AsyncIterator

from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ovid_core import AgentDefinition
from ovid_core.agents import AgentRuntime
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.routing import ModelRef
from ovid_core.runtime.context import RunContext
from ovid_core.runtime.events import AgentEvent, CapabilityEvent, ToolCallEvent, ToolProgressEvent, ToolResultEvent
from ovid_core.tools import BaseToolset, ToolExecutionContext
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import ScriptedModel
from tests.support.helpers import CONVERSATION_ID, RUN_ID
from tests.support.progress_consumer import BuildArguments, BuildTool, BuildToolset


def _build_definition(
    *,
    toolsets: tuple[BaseToolset[None], ...] = (),
    capabilities: tuple[BaseCapability[None], ...] = (),
) -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        toolsets=toolsets,
        capabilities=capabilities,
    )


async def _build_agent(model: FunctionModel, definition: AgentDefinition[None, str]) -> AgentRuntime[None, str]:
    return await create_agent_factory({'primary': model}).build(definition)


async def _stream_events(agent: AgentRuntime[None, str]) -> list[AgentEvent]:
    async with agent.stream('Build.', deps=None) as stream:
        return [event async for event in stream]


def _get_tool_events(events: list[AgentEvent]) -> list[tuple[str, str | None]]:
    return [
        (event.kind, event.tool_call_id)
        for event in events
        if isinstance(event, ToolCallEvent | ToolProgressEvent | CapabilityEvent | ToolResultEvent)
    ]


def _build_model() -> FunctionModel:
    return ScriptedModel(('build', {'target': 'app'}, 'call-1')).build_model()


async def test_toolset_tool_streams_progress_and_events_between_call_and_result() -> None:
    agent = await _build_agent(_build_model(), _build_definition(toolsets=(BuildToolset(BuildTool()),)))

    events = await _stream_events(agent)

    progress = [event for event in events if isinstance(event, ToolProgressEvent)]
    (emitted,) = [event for event in events if isinstance(event, CapabilityEvent)]
    assert _get_tool_events(events) == [
        ('tool_call', 'call-1'),
        ('tool_progress', 'call-1'),
        ('capability_event', 'call-1'),
        ('tool_progress', 'call-1'),
        ('tool_result', 'call-1'),
    ]
    assert [(event.tool_name, event.message, event.progress, event.data) for event in progress] == [
        ('build', '50%', 0.5, None),
        ('build', 'linked', None, {'files': 3}),
    ]
    assert (emitted.capability_id, emitted.event, emitted.payload, emitted.tool_name) == (
        None,
        'build.target',
        {'target': 'app'},
        'build',
    )
    assert [event.sequence for event in events] == list(range(len(events)))


async def test_capability_tool_events_name_the_capability() -> None:
    capability = BaseCapability[None](
        id='builder',
        description='Builds targets.',
        contributions=CapabilityContributions(tools=(BuildTool(),)),
    )
    agent = await _build_agent(_build_model(), _build_definition(capabilities=(capability,)))

    events = await _stream_events(agent)

    (emitted,) = [event for event in events if isinstance(event, CapabilityEvent)]
    assert (emitted.capability_id, emitted.event, emitted.tool_call_id) == ('builder', 'build.target', 'call-1')
    assert [event.message for event in events if isinstance(event, ToolProgressEvent)] == ['50%', 'linked']


async def test_deferred_capability_tool_streams_progress_after_the_model_loads_it() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        responses = sum(isinstance(message, ModelResponse) for message in messages)
        if responses == 0:
            yield {
                0: DeltaToolCall(name='load_capability', json_args=json.dumps({'id': 'builder'}), tool_call_id='load')
            }
        elif responses == 1:
            yield {0: DeltaToolCall(name='build', json_args=json.dumps({'target': 'lib'}), tool_call_id='call-2')}
        else:
            yield 'Built.'

    capability = BaseCapability[None](
        id='builder',
        description='Builds targets.',
        defer_loading=True,
        contributions=CapabilityContributions(tools=(BuildTool(),)),
    )
    agent = await _build_agent(FunctionModel(stream_function=respond), _build_definition(capabilities=(capability,)))

    events = await _stream_events(agent)

    (emitted,) = [event for event in events if isinstance(event, CapabilityEvent) and event.event == 'build.target']
    assert _get_tool_events(events)[-5:] == [
        ('tool_call', 'call-2'),
        ('tool_progress', 'call-2'),
        ('capability_event', 'call-2'),
        ('tool_progress', 'call-2'),
        ('tool_result', 'call-2'),
    ]
    assert (emitted.capability_id, emitted.payload) == ('builder', {'target': 'lib'})


async def test_tool_that_emits_completes_a_run_without_a_stream() -> None:
    agent = await _build_agent(_build_model(), _build_definition(toolsets=(BuildToolset(BuildTool()),)))

    result = await agent.run('Build.', deps=None)

    assert result.output == 'done'


async def test_context_without_a_sink_ignores_progress_and_events() -> None:
    tool = BuildTool()
    context = ToolExecutionContext(
        run=RunContext(deps=None, run_id=RUN_ID, conversation_id=CONVERSATION_ID), tool_call_id='c'
    )

    result = await tool.execute(context, BuildArguments(target='direct'))

    assert result.content == 'built direct'


async def test_cancelling_a_stream_while_a_tool_emits_leaves_no_pending_task() -> None:
    tool = BuildTool()
    tool.release.clear()
    agent = await _build_agent(_build_model(), _build_definition(toolsets=(BuildToolset(tool),)))
    before = asyncio.all_tasks()
    seen: list[str] = []

    async def consume() -> None:
        async with agent.stream('Build.', deps=None) as stream:
            async for event in stream:
                seen.append(event.kind)

    task = asyncio.create_task(consume())
    async with asyncio.timeout(5):
        while 'capability_event' not in seen:
            await asyncio.sleep(0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert tool.cancelled
    assert seen[-2:] == ['tool_progress', 'capability_event']
    assert asyncio.all_tasks() - before == set()
