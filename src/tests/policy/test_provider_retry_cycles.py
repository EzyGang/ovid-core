from collections.abc import AsyncIterator, Callable
from contextlib import suppress

import pytest
from pydantic_ai.exceptions import ModelHTTPError, ModelRateLimitError, ModelUnavailableError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentRunPolicy, OvidCoreError, ProviderRetryPolicy
from ovid_core.routing import ModelRef, ModelRouteRef
from ovid_core.runtime.events import AgentEvent, ProviderRetryEvent
from tests.support.agent_helpers import FALLBACK_SLEEP, RETRY_SLEEP, create_agent_factory


_DELAYS = (15.0, 30.0, 60.0, 60.0, 60.0)


def _build_failing_model(name: str, failures: int, calls: list[str]) -> FunctionModel:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        calls.append(name)
        if calls.count(name) <= failures:
            raise ModelHTTPError.for_category(ModelUnavailableError, status_code=503, model_name=name)
        yield 'answered'

    return FunctionModel(stream_function=respond, model_name=name)


async def _stream(runtimes: dict[str, FunctionModel], policy: ProviderRetryPolicy) -> list[AgentEvent]:
    route = len(runtimes) > 1
    agent = await create_agent_factory(runtimes, route=route).build(
        AgentDefinition(
            model=ModelRouteRef(name='answer') if route else ModelRef(name='primary'),
            deps_type=type(None),
            output_type=str,
            policy=AgentRunPolicy(provider_retry=policy),
        )
    )
    events: list[AgentEvent] = []
    with suppress(OvidCoreError):
        async with agent.stream('Hello.', deps=None) as stream:
            async for event in stream:
                events.append(event)

    return events


def _get_retries(events: list[AgentEvent]) -> list[tuple[int, int | None]]:
    return [(event.attempt, event.cycle) for event in events if isinstance(event, ProviderRetryEvent)]


@pytest.mark.parametrize(('failures', 'cycles', 'end'), ((12, 5, 'run_failed'), (4, 2, 'run_completed')))
async def test_model_retries_each_cycle_until_the_cycles_end(
    mocker: MockerFixture, failures: int, cycles: int, end: str
) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    events = await _stream(
        {'primary': _build_failing_model('primary', failures, calls)},
        ProviderRetryPolicy(max_attempts=2, recovery_delays_seconds=_DELAYS),
    )

    groups = [[(1, None), (2, cycle)] for cycle in range(1, cycles + 1)]
    assert _get_retries(events) == [retry for group in groups for retry in group] + [(1, None)] * (cycles == 5)
    assert events[-1].kind == end
    assert len(calls) == failures + (end == 'run_completed')
    waits = [call.args[0] for call in sleep.await_args_list][1::2]
    assert all(base / 2 <= wait <= base for wait, base in zip(waits, _DELAYS[:cycles], strict=True))


@pytest.mark.parametrize(('failures', 'cycles', 'end'), ((6, 5, 'run_failed'), (2, 2, 'run_completed')))
async def test_route_runs_each_cycle_after_every_candidate_failed(
    mocker: MockerFixture, failures: int, cycles: int, end: str
) -> None:
    retry_sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    sleep = mocker.patch(FALLBACK_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    events = await _stream(
        {name: _build_failing_model(name, failures, calls) for name in ('first', 'second')},
        ProviderRetryPolicy(max_attempts=1, recovery_delays_seconds=_DELAYS),
    )

    assert _get_retries(events) == [(2, cycle) for cycle in range(1, cycles + 1)]
    assert events[-1].kind == end
    assert calls == ['first', 'second'] * failures + ['first'] * (end == 'run_completed')
    waits = [call.args[0] for call in sleep.await_args_list]
    assert all(base / 2 <= wait <= base for wait, base in zip(waits, _DELAYS[:cycles], strict=True))
    retry_sleep.assert_not_awaited()


def _raise_quota_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    raise ModelHTTPError.for_category(
        ModelRateLimitError, status_code=429, model_name='primary', body={'error': {'message': 'Out of budget.'}}
    )


def _raise_authentication(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    raise ModelHTTPError(401, 'primary')


def _raise_invalid_request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    raise ModelHTTPError(400, 'primary')


def _raise_final_unavailable(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    raise ModelHTTPError.for_category(
        ModelUnavailableError, status_code=503, model_name='primary', headers={'x-should-retry': 'false'}
    )


def _filter_content(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    return ModelResponse(parts=[], finish_reason='content_filter')


@pytest.mark.parametrize(
    'respond',
    (_raise_quota_text, _raise_authentication, _raise_invalid_request, _raise_final_unavailable, _filter_content),
)
async def test_final_failures_start_no_cycle(
    mocker: MockerFixture, respond: Callable[[list[ModelMessage], AgentInfo], ModelResponse]
) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    def record(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append('primary')
        return respond(messages, info)

    agent = await create_agent_factory({'primary': FunctionModel(record, model_name='primary')}).build(
        AgentDefinition(
            model=ModelRef(name='primary'),
            deps_type=type(None),
            output_type=str,
            policy=AgentRunPolicy(provider_retry=ProviderRetryPolicy(recovery_delays_seconds=_DELAYS)),
        )
    )
    with pytest.raises(OvidCoreError):
        await agent.run('Hello.', deps=None)

    assert len(calls) == 1
    sleep.assert_not_awaited()


@pytest.mark.parametrize(('retry_after', 'lowest', 'highest'), ((90.0, 90.0, 90.0), (300.0, 7.5, 15.0)))
async def test_cycle_obeys_a_retry_after_up_to_two_minutes(
    mocker: MockerFixture, retry_after: float, lowest: float, highest: float
) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        calls.append('primary')
        if len(calls) == 1:
            raise ModelHTTPError.for_category(
                ModelRateLimitError, status_code=429, model_name='primary', retry_after=retry_after
            )
        yield 'answered'

    events = await _stream(
        {'primary': FunctionModel(stream_function=respond, model_name='primary')},
        ProviderRetryPolicy(recovery_delays_seconds=(15.0,)),
    )

    assert events[-1].kind == 'run_completed'
    assert _get_retries(events) == [(1, 1)]
    (wait,) = [call.args[0] for call in sleep.await_args_list]
    assert lowest <= wait <= highest
