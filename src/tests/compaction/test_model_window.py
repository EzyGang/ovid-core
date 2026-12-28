from collections.abc import AsyncIterator

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core import AgentDefinition
from ovid_core.compaction import CompactionCapability, ContextPruningCapability, InMemoryPrunedResultStore
from ovid_core.messages import AgentMessage, UserPromptPart
from ovid_core.routing import ModelRef
from ovid_core.runtime.events import CapabilityEvent
from tests.support.agent_helpers import create_agent_factory
from tests.support.pruning_consumer import build_definition, build_reader_model, get_payloads


HISTORY = (
    AgentMessage(role='request', parts=(UserPromptPart(content='detail ' * 300),)),
    AgentMessage(role='request', parts=(UserPromptPart(content='detail ' * 300),)),
)


@pytest.mark.parametrize(('context_window', 'compacts'), ((400, True), (100_000, False)))
async def test_a_ratio_uses_the_window_of_the_model_factory_when_the_model_does_not_know_it(
    context_window: int, compacts: bool
) -> None:
    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        yield 'Done.'

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=[TextPart('Summary.')])

    factory = create_agent_factory(
        {'primary': FunctionModel(summarize, stream_function=answer)}, context_window=context_window
    )
    capability = CompactionCapability[None](id='compaction', trigger_ratio=0.5, keep_messages=1)
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'), deps_type=type(None), output_type=str, capabilities=(capability,)
    )
    prepared = await factory.prepare(definition)

    async with factory.build_prepared(prepared).stream('Next.', deps=None, messages=HISTORY) as stream:
        events = [event.event async for event in stream if isinstance(event, CapabilityEvent)]

    assert prepared.context.context_window == context_window
    assert ('compaction.completed' in events) is compacts


async def test_pruning_uses_the_window_of_the_model_factory_when_the_model_does_not_know_it() -> None:
    model = build_reader_model(['mem://a.py', 'mem://a.py'], context_window=None)
    capability = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore())
    factory = create_agent_factory({'primary': model}, context_window=1_000_000)
    agent = await factory.build(build_definition(capability))

    async with agent.stream('Read a.py twice.', deps=None) as stream:
        events = [event async for event in stream]

    assert [payload['superseded'] for payload in get_payloads(events)] == [1]
