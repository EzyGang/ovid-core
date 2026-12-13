from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import prune_now
from ovid_core.compaction import ContextPruningCapability, InMemoryPrunedResultStore
from ovid_core.errors import AgentConstructionError
from ovid_core.messages import AgentMessage, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from ovid_core.runtime import ConversationId
from ovid_core.usage import RequestUsage
from tests.support.agent_helpers import create_agent_factory
from tests.support.pruning_consumer import TEXT, build_definition, build_reader_model, get_payloads, get_returns


NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)


async def test_a_warm_re_read_prunes_the_first_read_keeps_the_prefix_and_reads_the_original_back() -> None:
    store = InMemoryPrunedResultStore()
    conversation_id = ConversationId.new()
    path = 'mem://a.py'
    received: list[list[ModelMessage]] = []
    stored: list[bool] = []

    async def observe(messages: list[ModelMessage]) -> None:
        received.append(messages)
        stored.append(await store.get(conversation_id, 'c1') is not None)

    capability = ContextPruningCapability[None](id='pruning', originals=store)
    agent = await create_agent_factory({'primary': build_reader_model([path, path, 'pruned://c1'], observe)}).build(
        build_definition(capability)
    )

    async with agent.stream('Read a.py twice.', deps=None, conversation_id=conversation_id) as stream:
        events = [event async for event in stream]
    placeholder = get_returns(received[2])['c1']

    assert placeholder.startswith(f'[Pruned: read result for {path}, about ')
    assert placeholder.endswith('of the same resource. Read pruned://c1 to get the original output.]')
    assert stored == [False, False, True, True]
    assert received[3][:3] == received[2][:3]
    assert TEXT in get_returns(received[1])['c1']
    assert TEXT in get_returns(received[3])['c3']
    assert [(payload['gate'], payload['superseded'], payload['aged']) for payload in get_payloads(events)] == [
        ('warm_tail', 1, 0)
    ]
    assert get_payloads(events)[0]['first_changed_index'] == 2
    assert stream.result.output == 'done'


def _build_history(at: datetime, model: str) -> tuple[AgentMessage, ...]:
    def build_turn(call_id: str, tool: str, metadata: dict[str, Any] | None) -> tuple[AgentMessage, AgentMessage]:
        call = ToolCallPart(tool_name=tool, arguments={'path': 'a.py'}, tool_call_id=call_id)
        value = ToolReturnPart(tool_name=tool, content='word ' * 8_000, tool_call_id=call_id, metadata=metadata)
        response = AgentMessage(
            role='response', parts=(call,), request_usage=RequestUsage(), timestamp=at, model_name=model
        )
        return response, AgentMessage(role='request', parts=(value,))

    read = {'url': 'a.py', 'scheme': 'file', 'offset': None, 'next_offset': None, 'truncated': False}
    answer = AgentMessage(
        role='response', parts=(TextPart(content='ok'),), request_usage=RequestUsage(), timestamp=at, model_name=model
    )
    start = AgentMessage(role='request', parts=(UserPromptPart(content='Start.'),))
    return (
        start,
        *build_turn('r1', 'read', read),
        *build_turn('x1', 'bash', None),
        *build_turn('r2', 'read', read),
        answer,
    )


@pytest.mark.parametrize(
    ('age', 'model', 'expected'),
    [(timedelta(seconds=5_401), 'reader', [('cold_cache', 1, 0)]), (timedelta(), 'other', [('cold_cache', 1, 0)])]
    + [(timedelta(), 'reader', [])],
)
async def test_a_cold_cache_or_a_new_model_prunes_a_deep_superseded_read_and_a_warm_cache_does_not(
    mocker: MockerFixture, age: timedelta, model: str, expected: list[tuple[str, int, int]]
) -> None:
    clock = mocker.patch('ovid_core.adapters.pydantic_ai.pruning.datetime')
    clock.now.return_value = NOW

    capability = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore())
    agent = await create_agent_factory({'primary': build_reader_model([])}).build(build_definition(capability))

    async with agent.stream('Next.', deps=None, messages=_build_history(NOW - age, model)) as stream:
        events = [event async for event in stream]

    assert [(payload['gate'], payload['superseded'], payload['aged']) for payload in get_payloads(events)] == expected


async def test_without_automatic_pruning_no_request_prunes_and_prune_now_prunes_outside_the_tail() -> None:
    store = InMemoryPrunedResultStore()
    conversation_id = ConversationId.new()
    first, second = 'mem://a.py', 'mem://b.py'
    received: list[list[ModelMessage]] = []

    async def observe(messages: list[ModelMessage]) -> None:
        received.append(messages)

    capability = ContextPruningCapability[None](id='pruning', originals=store, automatic=False)
    agent = await create_agent_factory({'primary': build_reader_model([first, first, second], observe)}).build(
        build_definition(capability)
    )

    async with agent.stream('Read.', deps=None, conversation_id=conversation_id) as stream:
        [event async for event in stream]
    result = stream.result
    outcome = await prune_now(
        capability, conversation_id=conversation_id, messages=result.history, now=NOW, context_window=5_000
    )
    again = await prune_now(
        capability, conversation_id=conversation_id, messages=outcome.messages, now=NOW, context_window=5_000
    )
    original = await store.get(conversation_id, 'c1')

    assert all(TEXT in content for content in get_returns(received[-1]).values())
    assert (outcome.gate, outcome.superseded, outcome.aged, outcome.first_changed_index) == ('manual', 1, 1, 2)
    assert outcome.tokens_after < outcome.tokens_before
    assert outcome.rewritten_tokens > 0
    assert outcome.messages[-2:] == result.history[-2:]
    assert original is not None and TEXT in str(original.content)
    assert (again.gate, again.superseded, again.aged, again.first_changed_index) == (None, 0, 0, None)
    assert again.messages == outcome.messages


async def test_a_model_without_a_known_context_window_never_prunes_automatically() -> None:
    received: list[list[ModelMessage]] = []

    async def observe(messages: list[ModelMessage]) -> None:
        received.append(messages)

    capability = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore())
    model = build_reader_model(['mem://a.py', 'mem://a.py'], observe, context_window=None)
    agent = await create_agent_factory({'primary': model}).build(build_definition(capability))

    async with agent.stream('Read a.py twice.', deps=None) as stream:
        events = [event async for event in stream]

    assert get_payloads(events) == []
    assert [TEXT in content for content in get_returns(received[-1]).values()] == [True, True]


async def test_an_agent_accepts_only_one_pruning_capability() -> None:
    capabilities = [
        ContextPruningCapability[None](id=name, originals=InMemoryPrunedResultStore()) for name in ('one', 'two')
    ]

    with pytest.raises(AgentConstructionError, match="Resource handler ID 'pruned' is registered more than once"):
        await create_agent_factory({'primary': build_reader_model([])}).build(build_definition(*capabilities))
