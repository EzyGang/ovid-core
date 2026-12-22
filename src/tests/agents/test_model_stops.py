import json
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import (
    FinishReason,
    ModelMessage,
    ModelResponse,
    ModelResponsePart,
    ModelResponseStreamEvent,
    TextPart,
    ThinkingPart,
)
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
    FunctionStreamedResponse,
)
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ThinkingLevel
from pydantic_ai.usage import RequestUsage
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentRunError, ModelStopError, OvidCoreError
from ovid_core.capabilities import ProviderCapability, ThinkingCapabilityConfig
from ovid_core.capabilities.base import BaseCapability
from ovid_core.capabilities.history import HistoryProcessorCapability
from ovid_core.compaction import CompactionCapability
from ovid_core.messages.models import AgentMessage
from ovid_core.routing import ModelRef
from ovid_core.runtime.context import RunContext
from ovid_core.runtime.events import AgentEvent, CapabilityEvent, RunFailedEvent
from ovid_core.runtime.results import RunResult
from tests.support.agent_consumer import AddTool, AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory


_DEFINITION = AgentDefinition(model=ModelRef(name='primary'), deps_type=type(None), output_type=str)
_FOLLOW_UP = 'Your last response reached the output token limit before it gave an answer or a tool call.'


async def _think(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaThinkingCalls]:
    del messages, info
    yield {0: DeltaThinkingPart(content='secret thinking')}


@pytest.mark.parametrize(
    ('finish_reason', 'provider_details', 'message', 'details'),
    (
        (
            'length',
            {'finish_reason': 'max_tokens'},
            'The model ended the response early (stop reason: max_tokens)',
            {'finish_reason': 'length', 'stop_reason': 'max_tokens', 'output_tokens': 2},
        ),
        (
            'content_filter',
            {'finish_reason': 'provider_stop', 'refusal_category': 'policy', 'refusal': 'Secret explanation.'},
            'The model ended the response early (stop reason: provider_stop)',
            {
                'finish_reason': 'content_filter',
                'stop_reason': 'provider_stop',
                'category': 'policy',
                'output_tokens': 2,
            },
        ),
        (
            'content_filter',
            {'finish_reason': 'Stopped: secret text', 'refusal_category': 'x' * 41},
            'The model ended the response early (stop reason: content_filter)',
            {'finish_reason': 'content_filter', 'output_tokens': 2},
        ),
    ),
)
async def test_a_stop_without_output_reports_only_short_provider_tokens(
    mocker: MockerFixture,
    finish_reason: FinishReason,
    provider_details: dict[str, Any],
    message: str,
    details: dict[str, JsonValue],
) -> None:
    stream_events = FunctionStreamedResponse._get_event_iterator

    async def stop(response: FunctionStreamedResponse) -> AsyncIterator[ModelResponseStreamEvent]:
        async for event in stream_events(response):
            yield event
        response.finish_reason = finish_reason
        response.provider_details = provider_details

    mocker.patch.object(FunctionStreamedResponse, '_get_event_iterator', stop)
    agent = await create_agent_factory({'primary': FunctionModel(stream_function=_think)}).build(_DEFINITION)
    events: list[AgentEvent] = []
    with suppress(OvidCoreError):
        async with agent.stream('Hello.', deps=None) as stream:
            async for event in stream:
                events.append(event)

    failure = events[-1]
    assert isinstance(failure, RunFailedEvent)
    assert (failure.error_type, failure.code, failure.retryable) == ('ModelStopError', 'model_stopped', False)
    assert (failure.message, failure.details) == (message, details)


async def _keep_history(
    ctx: RunContext[AgentDependencies], history: tuple[AgentMessage, ...]
) -> tuple[AgentMessage, ...]:
    del ctx
    return history


@pytest.mark.parametrize(
    'capabilities',
    (
        (HistoryProcessorCapability(id='history', processor=_keep_history),),
        (CompactionCapability[AgentDependencies](id='compaction', trigger_tokens=10_000),),
    ),
    ids=('history processor', 'compaction above the trigger only with the stopped response'),
)
async def test_a_thinking_only_length_stop_gets_one_follow_up_at_a_lower_effort(
    mocker: MockerFixture, capabilities: tuple[BaseCapability[AgentDependencies], ...]
) -> None:
    add = json.dumps({'left': 1, 'right': 2})
    replies: list[DeltaThinkingCalls | DeltaToolCalls | str] = [
        {0: DeltaToolCall(name='add', json_args=add, tool_call_id='add-1')},
        {0: DeltaThinkingPart(content='Long thinking.')},
        {0: DeltaToolCall(name='add', json_args=add, tool_call_id='add-2')},
        'Three.',
    ]
    sent: list[tuple[list[ModelMessage], ThinkingLevel | None]] = []

    async def respond(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[DeltaThinkingCalls | DeltaToolCalls | str]:
        sent.append((messages, info.model_request_parameters.thinking))
        yield replies.pop(0)

    stream_events = FunctionStreamedResponse._get_event_iterator

    async def stop(response: FunctionStreamedResponse) -> AsyncIterator[ModelResponseStreamEvent]:
        async for event in stream_events(response):
            yield event
        if all(isinstance(part, ThinkingPart) for part in response.get().parts):
            response.finish_reason = 'length'
            response._usage = RequestUsage(input_tokens=100, output_tokens=20_000)

    mocker.patch.object(FunctionStreamedResponse, '_get_event_iterator', stop)
    model = FunctionModel(stream_function=respond, profile=ModelProfile(supports_thinking=True))
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset((AddTool(),)),),
        capabilities=(ProviderCapability(id='thinking', config=ThinkingCapabilityConfig(effort='high')), *capabilities),
    )
    agent = await create_agent_factory({'primary': model}).build(definition)
    async with agent.stream('Add.', deps=AgentDependencies(prefix='prefix')) as stream:
        events = [event async for event in stream]

    result = stream.result
    assert isinstance(result, RunResult)
    recoveries = [
        event.payload
        for event in events
        if isinstance(event, CapabilityEvent) and event.event in {'ovid.output_limit_recovery', 'compaction.started'}
    ]
    assert (result.output, recoveries) == ('Three.', [{'finish_reason': 'length', 'effort': 'medium'}])
    assert [effort for _, effort in sent] == ['high', 'high', 'medium', 'high']
    sent_parts = [part for messages, _ in sent for message in messages for part in message.parts]
    assert not any(isinstance(part, ThinkingPart) for part in sent_parts)
    assert _FOLLOW_UP in str(sent[2][0][-1].parts[-1])
    assert result.usage.request_count == 4
    for messages in (result.messages, result.history):
        finish_reasons = [message.finish_reason for message in messages if message.role == 'response']
        assert finish_reasons == [None, 'length', None, None]


@pytest.mark.parametrize(
    ('parts', 'details'),
    (
        ([ThinkingPart('Long thinking.')], {'finish_reason': 'length', 'output_tokens': 3}),
        ([], {'finish_reason': 'length'}),
    ),
)
async def test_a_second_length_stop_after_the_follow_up_ends_the_run(
    parts: list[ModelResponsePart], details: dict[str, JsonValue]
) -> None:
    sent: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        sent.append(messages)
        return ModelResponse(parts=list(parts), finish_reason='length')

    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(_DEFINITION)

    with pytest.raises(ModelStopError) as stopped:
        await agent.run('Hello.', deps=None)

    assert (len(sent), stopped.value.details) == (2, details)


async def test_a_length_stop_with_text_ends_the_run_with_that_text() -> None:
    calls: list[AgentInfo] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        calls.append(info)
        return ModelResponse(parts=[ThinkingPart('Thinking.'), TextPart('Partial.')], finish_reason='length')

    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(_DEFINITION)

    result = await agent.run('Hello.', deps=None)

    assert isinstance(result, RunResult)
    assert (result.output, len(calls)) == ('Partial.', 1)


async def test_an_unexpected_error_reports_only_its_class_name() -> None:
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise KeyError('secret key')

    agent = await create_agent_factory({'primary': FunctionModel(fail)}).build(_DEFINITION)

    with pytest.raises(AgentRunError) as failed:
        await agent.run('Hello.', deps=None)

    assert (str(failed.value), failed.value.details) == ('Agent run failed', {'cause': 'KeyError'})
