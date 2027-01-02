import asyncio
from collections.abc import AsyncIterator

import pytest
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError, ModelUnavailableError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pytest_mock import MockerFixture

from ovid_core import AgentRunPolicy, ProviderError, ProviderRetryPolicy
from ovid_core.runtime.events import AgentEvent, ProviderRetryEvent, RunFailedEvent
from tests.support.agent_helpers import RETRY_SLEEP, build_agent


_POLICY = AgentRunPolicy(provider_retry=ProviderRetryPolicy(max_attempts=3, initial_delay_seconds=0.5))


def _build_failing_model(failures: int) -> FunctionModel:
    attempts: list[int] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        attempts.append(len(attempts) + 1)
        if len(attempts) <= failures:
            raise ModelHTTPError.for_category(ModelUnavailableError, status_code=503, model_name='primary')
        yield 'answered'

    return FunctionModel(stream_function=respond, model_name='primary')


async def _stream(model: FunctionModel, events: list[AgentEvent]) -> None:
    agent = await build_agent(model, policy=_POLICY)
    async with agent.stream('Hello.', deps=None) as stream:
        async for event in stream:
            events.append(event)


def _build_retry_event(events: list[AgentEvent], *, sequence: int, attempt: int, delay: float) -> ProviderRetryEvent:
    return ProviderRetryEvent(
        run_id=events[0].run_id,
        conversation_id=events[0].conversation_id,
        sequence=sequence,
        attempt=attempt,
        delay_seconds=delay,
        failure_kind='ModelUnavailableError',
    )


async def test_stream_reports_one_retry_before_the_model_answers(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    events: list[AgentEvent] = []

    await _stream(_build_failing_model(1), events)

    (delay,) = [call.args[0] for call in sleep.await_args_list]
    assert [event.kind for event in events] == [
        'run_started',
        'provider_retry',
        'model_request_started',
        'text_delta',
        'usage_update',
        'usage_update',
        'run_completed',
    ]
    assert events[1] == _build_retry_event(events, sequence=1, attempt=1, delay=delay)


async def test_stream_reports_each_retry_when_every_attempt_fails(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    events: list[AgentEvent] = []

    with pytest.raises(ProviderError, match='status 503'):
        await _stream(_build_failing_model(3), events)

    first, second = [call.args[0] for call in sleep.await_args_list]
    assert [event.kind for event in events] == ['run_started', 'provider_retry', 'provider_retry', 'run_failed']
    assert events[1:3] == [
        _build_retry_event(events, sequence=1, attempt=1, delay=first),
        _build_retry_event(events, sequence=2, attempt=2, delay=second),
    ]


async def test_stream_reports_a_retry_while_its_wait_runs_and_stops_cleanly_during_it(mocker: MockerFixture) -> None:
    async def wait_until_cancelled(delay: float) -> None:
        del delay
        await asyncio.Event().wait()

    mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock(side_effect=wait_until_cancelled))
    agent = await build_agent(_build_failing_model(1), policy=_POLICY)

    async with agent.stream('Hello.', deps=None) as stream:
        async with asyncio.timeout(5):
            kinds = [(await anext(stream)).kind, (await anext(stream)).kind]
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await anext(stream)

    assert kinds == ['run_started', 'provider_retry']


async def test_rate_limited_stream_fails_with_a_retryable_code_and_the_requested_wait(mocker: MockerFixture) -> None:
    mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    events: list[AgentEvent] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        raise ModelHTTPError.for_category(
            ModelRateLimitError,
            status_code=429,
            model_name='primary',
            headers={'Retry-After': '2'},
            provider_error_code='rate_limit_exceeded',
        )
        yield 'unreachable'

    with pytest.raises(ProviderError, match='status 429'):
        await _stream(FunctionModel(stream_function=respond, model_name='primary'), events)

    failed = events[-1]
    assert isinstance(failed, RunFailedEvent)
    assert (failed.code, failed.retryable) == ('provider_rate_limit', True)
    assert failed.details == {
        'failure_kind': 'rate_limit',
        'status_code': 429,
        'provider_code': 'rate_limit_exceeded',
        'retry_after_seconds': 2.0,
    }
