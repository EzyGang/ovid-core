import json
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager

from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ovid_core import AgentDefinition, AgentStream, MessageCodec
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.compaction import ContextPruningCapability, InMemoryPrunedResultStore
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, RunContext, RunResult
from ovid_core.runtime.events import CapabilityEvent
from tests.support.agent_consumer import AddTool, AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory
from tests.support.pruning_consumer import build_definition, build_reader_model


type Reply = str | tuple[str, dict[str, JsonValue]]


def build_model(*replies: Reply) -> FunctionModel:
    script = iter(replies)

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        reply = next(script)
        if isinstance(reply, str):
            yield reply
            return
        name, arguments = reply
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(arguments), tool_call_id=f'call-{len(messages)}')}

    return FunctionModel(stream_function=stream, model_name='scripted')


async def collect_changes[Output](
    opened: AbstractAsyncContextManager[AgentStream[Output]],
) -> tuple[list[JsonValue], RunResult[Output]]:
    async with opened as stream:
        events = [event async for event in stream]

    changes = [
        event.payload
        for event in events
        if isinstance(event, CapabilityEvent) and event.event == 'ovid.prompt_prefix_changed'
    ]
    result = stream.result
    assert isinstance(result, RunResult)
    return changes, result


def build_change(step: int, piece: str, index: int | None = None, role: str | None = None) -> JsonValue:
    return {
        'step': step,
        'piece': piece,
        'message_index': index,
        'role': role,
        'input_tokens': 50,
        'cache_read_tokens': 0,
    }


async def test_repeated_requests_and_new_messages_at_the_end_emit_no_event() -> None:
    model = build_model('Hello.', 'Hello.', ('add', {'left': 1, 'right': 2}), 'Three.')
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        instructions=('Answer briefly.',),
        toolsets=(ConsumerToolset((AddTool(),)),),
    )
    agent = await create_agent_factory({'primary': model}).build(definition)
    deps, conversation_id = AgentDependencies(prefix='prefix'), ConversationId.new()
    codec = MessageCodec()

    first, _ = await collect_changes(agent.stream('Hi.', deps=deps, conversation_id=conversation_id))
    repeated, result = await collect_changes(agent.stream('Hi.', deps=deps, conversation_id=conversation_id))
    stored = tuple(codec.decode(codec.encode(message)) for message in result.history)
    extended, _ = await collect_changes(
        agent.stream('Add.', deps=deps, conversation_id=conversation_id, messages=stored)
    )

    assert (first, repeated, extended) == ([], [], [])


async def test_loading_a_capability_changes_the_tools_piece_of_the_next_request() -> None:
    capability = BaseCapability[AgentDependencies](
        id='arithmetic',
        description='Integer arithmetic',
        defer_loading=True,
        contributions=CapabilityContributions(instructions=('Add with the add tool.',), tools=(AddTool(),)),
    )
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(capability,),
    )
    model = build_model(('load_capability', {'id': 'arithmetic'}), 'Loaded.')
    agent = await create_agent_factory({'primary': model}).build(definition)

    changes, result = await collect_changes(agent.stream('Add.', deps=AgentDependencies(prefix='load')))

    assert result.output == 'Loaded.'
    assert changes == [build_change(2, 'tools')]


async def test_a_changed_system_prompt_changes_the_instructions_piece() -> None:
    prompts = ['Answer briefly.']

    def read_prompt(context: RunContext[AgentDependencies]) -> str:
        del context
        return prompts[-1]

    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        instructions=(read_prompt,),
    )
    agent = await create_agent_factory({'primary': build_model('Hello.', 'Hello again.')}).build(definition)
    deps, conversation_id = AgentDependencies(prefix='prompt'), ConversationId.new()

    _, result = await collect_changes(agent.stream('Hi.', deps=deps, conversation_id=conversation_id))
    prompts.append('Answer in detail.')
    changes, _ = await collect_changes(
        agent.stream('Again.', deps=deps, conversation_id=conversation_id, messages=result.history)
    )

    assert changes == [build_change(1, 'instructions')]


async def test_a_pruned_tool_result_names_its_message_without_content() -> None:
    path = 'mem://a.py'
    capability = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore())
    agent = await create_agent_factory({'primary': build_reader_model([path, path])}).build(
        build_definition(capability)
    )

    changes, result = await collect_changes(agent.stream('Read a.py twice.', deps=None))

    assert result.output == 'done'
    assert changes == [build_change(3, 'message', 2, 'request')]
