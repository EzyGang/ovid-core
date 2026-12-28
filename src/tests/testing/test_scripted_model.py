import asyncio

import pytest

from ovid_core import AgentDefinition, AgentFactory, AgentRunError, BaseModel, OvidAgent
from ovid_core.capabilities import BaseCapability
from ovid_core.compaction import CompactionCapability
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import AgentMessage, ToolReturnPart
from ovid_core.routing import ModelRef
from ovid_core.runtime import RunResult, TextDeltaEvent, ToolCallEvent
from ovid_core.testing import ScriptedModel
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.deferred_consumer import SafeTool


async def _build_agent[Output](
    model: ScriptedModel, output_type: type[Output], *capabilities: BaseCapability[AgentDependencies]
) -> OvidAgent[AgentDependencies, Output]:
    factory = AgentFactory(
        config=OvidConfig(models={'default': ModelConfig(provider='test', model='scripted')}), model_factory=model
    )

    return await factory.build(
        AgentDefinition(
            model=ModelRef(name='default'),
            deps_type=AgentDependencies,
            output_type=output_type,
            instructions=('Answer in one line.',),
            toolsets=(ConsumerToolset((SafeTool(),)),),
            capabilities=capabilities,
        )
    )


def _repeat_last_result(messages: tuple[AgentMessage, ...]) -> str:
    [result] = messages[-1].parts
    assert isinstance(result, ToolReturnPart)

    return f'The tool said: {result.content}'


async def test_a_run_answers_each_request_with_the_next_step_and_records_what_the_model_saw() -> None:
    model = ScriptedModel(('safe', {'value': 1}), [('safe', {'value': 2}), ('safe', {'value': 3}, 'mine')], 'Done.')

    result = await (await _build_agent(model, str)).run('Start.', deps=AgentDependencies(prefix='p'))

    assert isinstance(result, RunResult)
    assert result.output == 'Done.'
    assert [[part.kind for part in request[-1].parts] for request in model.requests] == [
        ['user_prompt'],
        ['tool_return'],
        ['tool_return', 'tool_return'],
    ]
    assert [part.tool_call_id for part in model.requests[2][-1].parts if isinstance(part, ToolReturnPart)] == [
        'call-2',
        'mine',
    ]
    assert model.visible_tools == [{'safe'}] * 3
    assert model.instructions == ['Answer in one line.'] * 3


async def test_a_stream_shows_the_text_and_the_calls_of_a_step_that_a_function_builds() -> None:
    release = asyncio.Event()

    async def wait_for_release(messages: tuple[AgentMessage, ...]) -> str:
        await release.wait()
        return _repeat_last_result(messages)

    model = ScriptedModel(lambda _: ['I look.', ('safe', {'value': 1})], wait_for_release)
    shown: list[str] = []

    async with (await _build_agent(model, str)).stream('Start.', deps=AgentDependencies(prefix='p')) as stream:
        async for event in stream:
            if isinstance(event, ToolCallEvent):
                shown.append(event.tool_name)
                release.set()
            elif isinstance(event, TextDeltaEvent):
                shown.append(event.content)

    assert shown == ['I look.', 'safe', 'The tool said: safe 1']


async def test_a_request_without_a_step_names_the_request() -> None:
    model = ScriptedModel(('safe', {'value': 1}))

    with pytest.raises(AgentRunError, match='no step for model request 2'):
        await (await _build_agent(model, str)).run('Start.', deps=AgentDependencies(prefix='p'))


async def test_each_model_id_can_have_its_own_script_and_records() -> None:
    child = ScriptedModel('Child.')
    main = ScriptedModel('Main.', 'Again.', models={'child': child})
    models = {name: ModelConfig(provider='test', model='scripted') for name in ('main', 'child')}
    factory = AgentFactory(config=OvidConfig(models=models), model_factory=main)
    outputs = []
    for name in ('main', 'child', 'main'):
        agent = await factory.build(
            AgentDefinition(model=ModelRef(name=name), deps_type=type(None), output_type=str, instructions=(name,))
        )
        outputs.append((await agent.run('Start.', deps=None)).output)

    assert outputs == ['Main.', 'Child.', 'Again.']
    assert (child.instructions, main.instructions) == (['child'], ['main', 'main'])


async def test_a_call_of_the_output_tool_gives_a_structured_output() -> None:
    class Answer(BaseModel):
        value: int

    model = ScriptedModel(('final_result', {'value': 7}))

    result = await (await _build_agent(model, Answer)).run('Start.', deps=AgentDependencies(prefix='p'))

    assert isinstance(result, RunResult)
    assert result.output == Answer(value=7)


async def test_the_window_and_the_usage_of_a_stream_start_a_compaction() -> None:
    model = ScriptedModel('First.', 'Summary.', 'Second.', context_window=1_000)
    agent = await _build_agent(model, str, CompactionCapability(id='compaction', trigger_ratio=0.5, keep_messages=0))
    deps = AgentDependencies(prefix='p')

    async with agent.stream('word ' * 320, deps=deps) as stream:
        async for _ in stream:
            pass
    result = await agent.run('next ' * 120, deps=deps, messages=stream.result.messages)

    assert isinstance(result, RunResult)
    assert result.output == 'Second.'
    assert 'Summary.' in str(model.requests[2])
    assert 'word word' not in str(model.requests[2])
