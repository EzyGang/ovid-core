import json
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager

import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.providers.anthropic import AnthropicProvider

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


def build_change(
    step: int, piece: str, index: int | None = None, role: str | None = None, input_tokens: int = 50
) -> JsonValue:
    return {
        'step': step,
        'piece': piece,
        'message_index': index,
        'role': role,
        'input_tokens': input_tokens,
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


def build_anthropic_model() -> AnthropicModel:
    """Answer one `load_capability` call, then `Loaded.`, as Anthropic stream events."""
    blocks = (
        {'type': 'tool_use', 'id': 'load', 'name': 'load_capability', 'input': {'id': 'arithmetic'}},
        {'type': 'text', 'text': 'Loaded.'},
    )
    usage = {'input_tokens': 10, 'output_tokens': 2}
    message = {'id': 'msg', 'type': 'message', 'role': 'assistant', 'model': 'claude-haiku-5-5', 'content': []}
    replies = iter(
        (
            {'type': 'message_start', 'message': {**message, 'usage': usage}},
            {'type': 'content_block_start', 'index': 0, 'content_block': block},
            {'type': 'content_block_stop', 'index': 0},
            {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 2}},
            {'type': 'message_stop'},
        )
        for block in blocks
    )

    def respond(request: httpx2.Request) -> httpx2.Response:
        del request
        events = ''.join(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n' for event in next(replies))
        return httpx2.Response(200, text=events, headers={'content-type': 'text/event-stream'})

    client = AsyncAnthropic(api_key='test', http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    return AnthropicModel('claude-haiku-5-5', provider=AnthropicProvider(anthropic_client=client))


@pytest.mark.parametrize(
    ('build', 'expected'),
    (
        (lambda: build_model(('load_capability', {'id': 'arithmetic'}), 'Loaded.'), build_change(2, 'tools')),
        (build_anthropic_model, build_change(2, 'instructions', input_tokens=10)),
    ),
)
async def test_loading_a_capability_names_the_first_piece_that_the_provider_receives_changed(
    build: Callable[[], Model], expected: JsonValue
) -> None:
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
        instructions=('Answer briefly.',),
        capabilities=(capability,),
    )
    agent = await create_agent_factory({'primary': build()}).build(definition)

    changes, result = await collect_changes(agent.stream('Add.', deps=AgentDependencies(prefix='load')))

    assert result.output == 'Loaded.'
    assert changes == [expected]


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
