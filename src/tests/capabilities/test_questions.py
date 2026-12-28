from ovid_core import AgentDefinition, AgentFactory, OvidAgent
from ovid_core.capabilities import AskUserCapability
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import AgentMessage, ToolReturnPart
from ovid_core.routing import ModelRef
from ovid_core.runtime import DeferredRunResult, RunResult
from ovid_core.testing import ScriptedModel
from ovid_core.tools import ToolCallReturned


QUESTION = ('ask_user', {'question': 'Which color?', 'options': ['red', 'blue']}, 'ask-1')


async def build_agent(model: ScriptedModel, capability: AskUserCapability[None]) -> OvidAgent[None, str]:
    config = OvidConfig(models={'default': ModelConfig(provider='test', model='scripted')})
    definition = AgentDefinition[None, str](
        model=ModelRef(name='default'), deps_type=type(None), output_type=str, capabilities=(capability,)
    )
    return await AgentFactory(config=config, model_factory=model).build(definition)


def get_answer(messages: tuple[AgentMessage, ...]) -> str:
    [answer] = [str(part.content) for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
    return answer


async def test_question_waits_for_the_answer_of_the_user() -> None:
    agent = await build_agent(ScriptedModel(QUESTION, 'Blue it is.'), AskUserCapability())

    deferred = await agent.run('Paint.', deps=None)

    assert isinstance(deferred, DeferredRunResult)
    assert [(call.kind, call.tool_name, call.arguments) for call in deferred.requests.calls] == [
        ('question', 'ask_user', QUESTION[1])
    ]
    completed = await agent.run(
        resume=deferred.requests.resume({'ask-1': ToolCallReturned(value='blue')}),
        deps=None,
        messages=deferred.history,
    )
    assert isinstance(completed, RunResult)
    assert completed.output == 'Blue it is.'
    assert get_answer(completed.messages) == 'blue'


async def test_question_without_a_user_returns_the_text_of_the_application() -> None:
    model = ScriptedModel(QUESTION, 'Red.')
    capability = AskUserCapability[None](tool_description='Ask the painter.', unattended_answer='Choose yourself.')

    result = await (await build_agent(model, capability)).run('Paint.', deps=None)

    assert isinstance(result, RunResult)
    assert get_answer(result.messages) == 'Choose yourself.'
    assert [tool.description for tool in capability.contributions.tools] == ['Ask the painter.']
