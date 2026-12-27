from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from pydantic_ai.exceptions import ModelContextWindowExceededError
from pydantic_ai.messages import CompactionPart, ModelMessage, ModelRequest, ModelResponse, TextPart
from pydantic_ai.messages import UserPromptPart as PydanticUserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentFactory
from ovid_core.compaction import CompactionCapability
from ovid_core.config import OvidConfig
from ovid_core.errors import CompactionUnavailableError, ContextWindowError, ProviderError
from ovid_core.messages import AgentMessage, AppEntryPart, OpaqueRequestPart, UserPromptPart
from ovid_core.messages import TextPart as OvidTextPart
from ovid_core.routing import ModelRef
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.sessions import CompactionDecision, CompactionRequest, SessionHookRunner
from ovid_core.usage import RequestUsage
from tests.support.agent_helpers import RuntimeFactory, create_agent_factory, fail_request
from tests.support.session_consumer import RecordingSessionHook, build_session_context


ENTRY = AppEntryPart(entry_type='bookmark', data={'line': 3})


def _build_turns(*indexes: int) -> tuple[AgentMessage, ...]:
    return tuple(
        message
        for index in indexes
        for message in (
            AgentMessage(role='request', parts=(UserPromptPart(content=f'Question {index}: {"detail " * 40}'),)),
            AgentMessage(
                role='response',
                parts=(OvidTextPart(content=f'Answer {index}.'),),
                request_usage=RequestUsage(),
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            ),
        )
    )


HISTORY = (*_build_turns(1), AgentMessage(role='request', parts=(ENTRY,)), *_build_turns(2, 3))


def _respond_with_summary(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    return ModelResponse(parts=[TextPart('Summary of the questions.')])


def _build_definition(capability: CompactionCapability[None] | None) -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=() if capability is None else (capability,),
    )


def _find_summary_index(history: tuple[AgentMessage, ...]) -> int:
    return next(
        index
        for index, message in enumerate(history)
        if any(isinstance(part, OpaqueRequestPart) and part.part_kind == 'compaction' for part in message.parts)
    )


async def test_history_above_the_trigger_is_summarized_by_the_factory_model_before_the_request(
    mocker: MockerFixture,
) -> None:
    received: list[list[ModelMessage]] = []

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del info
        received.append(messages)
        yield 'Done.'

    runtimes = RuntimeFactory(
        {'primary': FunctionModel(stream_function=answer), 'summary': FunctionModel(_respond_with_summary)}
    )
    build = mocker.spy(runtimes, 'build')
    config = OvidConfig.model_validate(
        {'models': {name: {'provider': 'test', 'model': name} for name in runtimes.runtimes}}
    )
    capability = CompactionCapability[None](
        id='compaction',
        summarizer=ModelRef(name='summary'),
        trigger_ratio=0.5,
        context_window=400,
        keep_messages=1,
        summary_prompt='Summarize briefly.\n\n{messages}',
    )
    agent = await AgentFactory(config=config, model_factory=runtimes).build(_build_definition(capability))

    async with agent.stream('Next question.', deps=None, messages=HISTORY) as stream:
        events = [event async for event in stream]
    result = stream.result
    compaction = [
        event for event in events if isinstance(event, CapabilityEvent) and event.capability_id == 'compaction'
    ]
    summary = _find_summary_index(result.history)

    assert sorted(call.kwargs['model_id'] for call in build.call_args_list) == ['primary', 'summary']
    assert [part.content for message in received[0] for part in message.parts if isinstance(part, CompactionPart)] == [
        'Summary of the questions.'
    ]
    assert isinstance(received[0][-1], ModelRequest)
    assert received[0][-1].parts[-1] == PydanticUserPromptPart('Next question.', timestamp=mocker.ANY)
    assert len(received[0]) < len(HISTORY) + 1
    assert [event.event for event in compaction] == ['compaction.started', 'compaction.completed']
    started, completed = (event.payload for event in compaction)
    assert isinstance(started, dict)
    assert isinstance(completed, dict)
    assert completed['tokens'] < started['tokens']
    assert isinstance(completed['usage'], dict)
    assert completed['usage']['request_count'] == 1
    assert result.output == 'Done.'
    assert result.usage.request_count == 1
    assert result.history[summary - 1].parts == (ENTRY,)
    assert sum(message.holds_app_entries for message in result.history) == 1


async def test_manual_compaction_returns_a_shorter_history_with_the_augmented_summary_and_app_entries() -> None:
    prompts: list[str] = []

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        prompts.extend(part.content for part in messages[-1].parts if isinstance(part, PydanticUserPromptPart))
        return ModelResponse(parts=[TextPart('Summary of the questions.')])

    capability = CompactionCapability[None](
        id='compaction',
        trigger_tokens=10_000,
        keep_tokens=1,
        summary_augmenters=(lambda messages: f'<summarized>{len(messages)}</summarized>', lambda messages: ''),
    )
    agent = await create_agent_factory({'primary': FunctionModel(summarize)}).build(_build_definition(capability))

    result = await agent.compact(HISTORY, instructions='Keep the failing command.')
    summary = _find_summary_index(result.history)
    part = result.history[summary].parts[0]

    assert isinstance(part, OpaqueRequestPart)
    assert part.payload['content'] == 'Summary of the questions.\n\n<summarized>5</summarized>'
    assert result.history[summary - 1].parts == (ENTRY,)
    assert result.history[-1] == HISTORY[-1]
    assert len(result.history) < len(HISTORY)
    assert result.tokens_after < result.tokens_before
    assert result.usage.request_count == 1
    assert 'Keep the failing command.' in prompts[0]


async def test_history_above_the_trigger_without_older_messages_keeps_the_history_and_reports_no_summary() -> None:
    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        yield 'Done.'

    capability = CompactionCapability[None](id='compaction', trigger_tokens=1)
    model = FunctionModel(stream_function=answer)
    agent = await create_agent_factory({'primary': model}).build(_build_definition(capability))

    async with agent.stream('Next question.', deps=None, messages=HISTORY) as stream:
        payloads = [event.payload async for event in stream if isinstance(event, CapabilityEvent)]
    started, completed = payloads

    assert isinstance(started, dict)
    assert isinstance(completed, dict)
    assert completed['tokens'] == started['tokens']
    assert isinstance(completed['usage'], dict)
    assert completed['usage']['request_count'] == 0
    assert stream.result.output == 'Done.'
    assert not any(isinstance(part, OpaqueRequestPart) for message in stream.result.history for part in message.parts)


async def test_summary_failure_in_a_run_sends_the_request_without_a_summary() -> None:
    received: list[list[ModelMessage]] = []

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del info
        received.append(messages)
        yield 'Done.'

    capability = CompactionCapability[None](id='compaction', trigger_tokens=1, keep_messages=1)
    model = FunctionModel(fail_request, stream_function=answer)
    agent = await create_agent_factory({'primary': model}).build(_build_definition(capability))

    async with agent.stream('Next question.', deps=None, messages=HISTORY) as stream:
        payloads = [event.payload async for event in stream if isinstance(event, CapabilityEvent)]
    started, completed = payloads

    assert isinstance(started, dict)
    assert isinstance(completed, dict)
    assert completed['tokens'] == started['tokens']
    assert stream.result.output == 'Done.'
    assert len(received) == 1
    assert not any(isinstance(part, CompactionPart) for message in received[0] for part in message.parts)


async def test_a_capability_that_is_not_automatic_compacts_only_on_request() -> None:
    received: list[list[ModelMessage]] = []

    async def refuse(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del info
        received.append(messages)
        raise ModelContextWindowExceededError('primary', 'too long')
        yield ''

    capability = CompactionCapability[None](id='compaction', automatic=False, trigger_tokens=1, keep_messages=1)
    model = FunctionModel(_respond_with_summary, stream_function=refuse)
    agent = await create_agent_factory({'primary': model}).build(_build_definition(capability))

    with pytest.raises(ContextWindowError):
        async with agent.stream('Next question.', deps=None, messages=HISTORY) as stream:
            async for _ in stream:
                pass
    compacted = await agent.compact(HISTORY)
    unchanged = await agent.compact(HISTORY[:1])

    assert [len(messages) for messages in received] == [7]
    assert (compacted.compacted, unchanged.compacted) == (True, False)
    assert unchanged.history == HISTORY[:1]


async def test_before_compact_cancel_keeps_the_history_without_a_summary() -> None:
    calls: list[str] = []

    def summarize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('summary')
        return _respond_with_summary(messages, info)

    capability = CompactionCapability[None](id='compaction', trigger_tokens=10_000)
    agent = await create_agent_factory({'primary': FunctionModel(summarize)}).build(_build_definition(capability))
    cancel = CompactionDecision(cancel=True)
    runner = SessionHookRunner((RecordingSessionHook('guard', [], compaction=cancel),), timeout_seconds=1)

    result = await runner.compact(
        build_session_context(*HISTORY),
        CompactionRequest(history=HISTORY),
        compact=lambda request: agent.compact(request.history, instructions=request.instructions),
    )

    assert result is cancel
    assert calls == []


async def test_manual_compaction_needs_a_capability_and_reports_provider_failures() -> None:
    plain = await create_agent_factory({'primary': FunctionModel(_respond_with_summary)}).build(_build_definition(None))
    capability = CompactionCapability[None](id='compaction', trigger_tokens=10_000, keep_messages=1)
    failing = await create_agent_factory({'primary': FunctionModel(fail_request)}).build(_build_definition(capability))

    with pytest.raises(CompactionUnavailableError):
        await plain.compact(HISTORY)
    with pytest.raises(ProviderError):
        await failing.compact(HISTORY)
