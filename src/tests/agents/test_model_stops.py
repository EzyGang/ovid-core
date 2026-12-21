from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any

import pytest
from pydantic_ai.messages import FinishReason, ModelMessage, ModelResponse, ModelResponseStreamEvent
from pydantic_ai.models.function import (
    AgentInfo,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    FunctionModel,
    FunctionStreamedResponse,
)
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentRunError, OvidCoreError
from ovid_core.routing import ModelRef
from ovid_core.runtime.events import AgentEvent, RunFailedEvent
from tests.support.agent_helpers import create_agent_factory


_DEFINITION = AgentDefinition(model=ModelRef(name='primary'), deps_type=type(None), output_type=str)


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
            {'finish_reason': 'length', 'stop_reason': 'max_tokens'},
        ),
        (
            'content_filter',
            {'finish_reason': 'provider_stop', 'refusal_category': 'policy', 'refusal': 'Secret explanation.'},
            'The model ended the response early (stop reason: provider_stop)',
            {'finish_reason': 'content_filter', 'stop_reason': 'provider_stop', 'category': 'policy'},
        ),
        (
            'content_filter',
            {'finish_reason': 'Stopped: secret text', 'refusal_category': 'x' * 41},
            'The model ended the response early (stop reason: content_filter)',
            {'finish_reason': 'content_filter'},
        ),
    ),
)
async def test_a_stop_without_output_reports_only_short_provider_tokens(
    mocker: MockerFixture,
    finish_reason: FinishReason,
    provider_details: dict[str, Any],
    message: str,
    details: dict[str, str],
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


async def test_an_unexpected_error_reports_only_its_class_name() -> None:
    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise KeyError('secret key')

    agent = await create_agent_factory({'primary': FunctionModel(fail)}).build(_DEFINITION)

    with pytest.raises(AgentRunError) as failed:
        await agent.run('Hello.', deps=None)

    assert (str(failed.value), failed.value.details) == ('Agent run failed', {'cause': 'KeyError'})
