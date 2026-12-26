from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core.agents import AgentDefinition
from ovid_core.capabilities import HistoryProcessorCapability
from ovid_core.messages import AgentMessage, AppEntryPart, UserPromptPart
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, RunContext, RunId
from tests.child_runs.child_helpers import StepModel
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import SafeTool


async def test_history_processor_replaces_active_history_between_model_requests() -> None:
    async def compact(ctx: RunContext[None], messages: tuple[AgentMessage, ...]) -> tuple[AgentMessage, ...]:
        del ctx
        if len(messages) < 3:
            return messages
        return (
            AgentMessage(role='request', parts=(UserPromptPart(content='<context-summary>summary</context-summary>'),)),
            messages[-1],
        )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        return ModelResponse(parts=(TextPart(f'{len(messages)} messages'),))

    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(HistoryProcessorCapability(id='history', processor=compact),),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)
    first = await agent.run('First.', deps=None)
    second = await agent.run('Second.', deps=None, messages=first.history)

    assert first.output == '1 messages'
    assert second.output == '1 messages'
    assert len(second.messages) == 2
    assert len(second.history) == 3
    summary = second.history[0].parts[0]
    assert isinstance(summary, UserPromptPart)
    assert summary.content.startswith('<context-summary>')


async def test_history_processor_replacement_keeps_app_entries_after_the_replacement() -> None:
    async def keep_last(ctx: RunContext[None], messages: tuple[AgentMessage, ...]) -> tuple[AgentMessage, ...]:
        del ctx
        return messages[-1:]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=(TextPart('Done.'),))

    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(HistoryProcessorCapability(id='history', processor=keep_last),),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)
    entry = AppEntryPart(entry_type='bookmark')
    history = (
        AgentMessage(role='request', parts=(UserPromptPart(content='Old.'),)),
        AgentMessage(role='request', parts=(entry,)),
    )

    result = await agent.run('New.', deps=None, messages=history)

    assert [message.parts for message in result.history[:2]] == [(entry,), (UserPromptPart(content='New.'),)]
    assert [message.role for message in result.history] == ['request', 'request', 'response']


async def test_an_unchanged_history_keeps_the_original_messages() -> None:
    async def keep(ctx: RunContext[AgentDependencies], messages: tuple[AgentMessage, ...]) -> tuple[AgentMessage, ...]:
        del ctx
        return messages

    model = StepModel((('safe', {'value': 1}, 'c1'),))
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset((SafeTool(),)),),
        capabilities=(HistoryProcessorCapability(id='history', processor=keep),),
    )
    agent = await create_agent_factory({'primary': model.build_model()}).build(definition)

    async with agent.stream('Go.', deps=AgentDependencies(prefix='p')) as stream:
        async for _ in stream:
            pass

    [first, second] = model.requests
    assert second[0].parts[0] is first[0].parts[0]


async def test_history_processor_receives_the_run_identifiers_through_the_context() -> None:
    run_id = RunId.new()
    conversation_id = ConversationId.new()
    contexts: list[RunContext[None]] = []

    async def record(ctx: RunContext[None], messages: tuple[AgentMessage, ...]) -> tuple[AgentMessage, ...]:
        contexts.append(ctx)
        return messages

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=(TextPart('Done.'),))

    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(HistoryProcessorCapability(id='history', processor=record),),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)

    await agent.run('Go.', deps=None, run_id=run_id, conversation_id=conversation_id)

    assert [(ctx.run_id, ctx.conversation_id) for ctx in contexts] == [(run_id, conversation_id)]
