from collections.abc import Callable

import pytest
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelOverloadedError,
    ModelQuotaExceededError,
    ModelRateLimitError,
    ModelUnavailableError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentRunPolicy, ProviderError, ProviderRetryPolicy
from ovid_core.routing import ModelRef, ModelRouteRef
from tests.support.agent_helpers import RETRY_SLEEP, create_agent_factory


def _build_unavailable_response(
    name: str, calls: list[str]
) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        calls.append(name)
        raise ModelHTTPError.for_category(ModelUnavailableError, status_code=503, model_name=name)

    return request


def _build_answering_response(calls: list[str]) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        calls.append('second')
        return ModelResponse(parts=[TextPart('second answered')])

    return request


async def _route_run(first: FunctionModel, calls: list[str]) -> str:
    factory = create_agent_factory(
        {'first': first, 'second': FunctionModel(_build_answering_response(calls), model_name='second')},
        route=True,
    )
    agent = await factory.build(
        AgentDefinition(model=ModelRouteRef(name='answer'), deps_type=type(None), output_type=str)
    )

    return (await agent.run('Hello.', deps=None)).output


def test_provider_retry_policy_defaults() -> None:
    assert AgentRunPolicy().provider_retry == ProviderRetryPolicy(
        max_attempts=4,
        initial_delay_seconds=1.0,
        overload_initial_delay_seconds=10.0,
        max_delay_seconds=60.0,
        recovery_delays_seconds=(),
    )


async def test_policy_sets_attempts_and_backoff(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []
    policy = AgentRunPolicy(provider_retry=ProviderRetryPolicy(max_attempts=2, initial_delay_seconds=0.5))
    factory = create_agent_factory(
        {'primary': FunctionModel(_build_unavailable_response('primary', calls), model_name='primary')}
    )
    agent = await factory.build(
        AgentDefinition(model=ModelRef(name='primary'), deps_type=type(None), output_type=str, policy=policy)
    )

    with pytest.raises(ProviderError, match='status 503'):
        await agent.run('Hello.', deps=None)

    assert calls == ['primary', 'primary']
    delay = sleep.await_args.args[0]
    assert 0.25 <= delay <= 0.5


async def test_route_retries_a_transient_failure_on_the_candidate_before_it_falls_back(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    output = await _route_run(FunctionModel(_build_unavailable_response('first', calls), model_name='first'), calls)

    assert output == 'second answered'
    assert calls == ['first', 'first', 'first', 'first', 'second']
    assert sleep.await_count == 3


async def test_route_falls_back_from_an_eligible_non_transient_failure_without_retry(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    def raise_quota_error(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        calls.append('first')
        raise ModelHTTPError.for_category(
            ModelQuotaExceededError,
            status_code=429,
            model_name='first',
            provider_error_code='insufficient_quota',
        )

    output = await _route_run(FunctionModel(raise_quota_error, model_name='first'), calls)

    assert output == 'second answered'
    assert calls == ['first', 'second']
    sleep.assert_not_awaited()


@pytest.mark.parametrize(
    'error',
    (
        ModelHTTPError.for_category(
            ModelRateLimitError,
            status_code=429,
            model_name='first',
            body={'error': {'message': 'Quota exceeded for this month.'}},
        ),
        ModelHTTPError(402, 'first', {'error': {'type': 'billing_error', 'message': 'Add a payment method.'}}),
    ),
)
async def test_route_falls_back_from_a_quota_text_failure_without_retry(
    mocker: MockerFixture, error: ModelHTTPError
) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    calls: list[str] = []

    def raise_quota_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        calls.append('first')
        raise error

    output = await _route_run(FunctionModel(raise_quota_text, model_name='first'), calls)

    assert output == 'second answered'
    assert calls == ['first', 'second']
    sleep.assert_not_awaited()


@pytest.mark.parametrize('category', (ModelOverloadedError, ModelUnavailableError))
async def test_overload_without_retry_after_waits_ten_seconds_and_doubles(
    mocker: MockerFixture, category: type[ModelUnavailableError]
) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())

    def raise_overload(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise ModelHTTPError.for_category(category, status_code=529, model_name='primary')

    agent = await create_agent_factory({'primary': FunctionModel(raise_overload, model_name='primary')}).build(
        AgentDefinition(model=ModelRef(name='primary'), deps_type=type(None), output_type=str)
    )
    with pytest.raises(ProviderError, match='status 529'):
        await agent.run('Hello.', deps=None)

    assert [call.args[0] for call in sleep.await_args_list] == [10.0, 20.0, 40.0]
