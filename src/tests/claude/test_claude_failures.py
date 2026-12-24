import time
from typing import cast

import httpx2
import pytest
from pydantic import JsonValue
from pydantic_ai.models import Model
from pytest_mock import MockerFixture

import tests.support.agent_consumer as consumer
from ovid_core import AuthenticationError, OvidCoreError, ProviderError, ProviderFailureKind
from ovid_core.adapters.pydantic_ai._claude_http import _ClaudeTransport
from ovid_core.config import ModelConfig
from ovid_core.runtime.events import AgentEvent
from tests.support.agent_consumer import AgentDependencies
from tests.support.agent_helpers import RETRY_SLEEP, create_agent_factory
from tests.support.claude_api import build_claude_error_response, open_claude_factory
from tests.support.helpers import make_claude_tokens


_CONFIG = ModelConfig(provider='claude-subscription', model='claude-sonnet-5', settings={'max_tokens': 1024})


async def _run_ovid(responses: list[httpx2.Response]) -> tuple[ProviderError, Model]:
    def handle_backend_request(_request: httpx2.Request) -> httpx2.Response:
        return responses.pop(0)

    async with open_claude_factory(handle_backend_request) as (factory, _store):
        handle = await factory.build(model_id='primary', config=_CONFIG)
        runtime = cast(Model, handle.runtime)
        async with runtime:
            agent = await create_agent_factory({'primary': runtime}).build(consumer.build_text_definition())
            with pytest.raises(ProviderError) as raised:
                await agent.run('Hello.', deps=AgentDependencies(prefix='claude'))

    return raised.value, runtime


async def _sanitize_response(response: httpx2.Response) -> httpx2.Response:
    transport = _ClaudeTransport(httpx2.MockTransport(lambda _request: response))
    sanitized = await transport.handle_async_request(httpx2.Request('POST', 'https://api.example/v1/messages'))
    await sanitized.aread()
    await transport.aclose()

    return sanitized


async def test_subscription_limit_stops_the_run_with_the_reset_time(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    reset = int(time.time()) + 3600
    responses = [
        build_claude_error_response(
            429,
            'rate limited',
            anthropic_ratelimit_unified_reset=str(reset),
            anthropic_ratelimit_unified_representative_claim='five_hour',
            retry_after_ms='1000',
        )
    ]

    error, _runtime = await _run_ovid(responses)

    assert (error.failure_kind, error.provider_code) == (ProviderFailureKind.RATE_LIMIT, 'subscription_limit')
    assert error.retry_after_seconds is not None
    assert 3590 < error.retry_after_seconds <= 3600
    assert responses == []
    sleep.assert_not_awaited()


async def test_should_retry_false_stops_the_retry(mocker: MockerFixture) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    responses = [build_claude_error_response(503, 'unavailable', x_should_retry='false')]

    error, _runtime = await _run_ovid(responses)

    assert error.status_code == 503
    assert responses == []
    sleep.assert_not_awaited()


@pytest.mark.parametrize(
    ('refresh_status', 'error_type', 'message', 'attempts'),
    [
        (401, AuthenticationError, 'Provider authentication failed', 1),
        (503, ProviderError, 'Provider request failed (unavailable)', 4),
    ],
)
async def test_streamed_run_retries_an_unreachable_login_server_but_not_a_refused_login(
    mocker: MockerFixture, refresh_status: int, error_type: type[OvidCoreError], message: str, attempts: int
) -> None:
    sleep = mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    refreshes: list[httpx2.Request] = []
    events: list[AgentEvent] = []

    def handle_oauth_request(request: httpx2.Request) -> httpx2.Response:
        refreshes.append(request)
        return httpx2.Response(refresh_status)

    tokens = make_claude_tokens().model_copy(update={'expires_at': time.time() - 1})
    async with open_claude_factory(
        lambda _request: httpx2.Response(500), tokens=tokens, oauth=handle_oauth_request
    ) as (factory, _store):
        runtime = cast(Model, (await factory.build(model_id='primary', config=_CONFIG)).runtime)
        async with runtime:
            agent = await create_agent_factory({'primary': runtime}).build(consumer.build_text_definition())
            with pytest.raises(error_type) as raised:
                async with agent.stream('Hello.', deps=AgentDependencies(prefix='claude')) as stream:
                    async for event in stream:
                        events.append(event)

    failed = events[-1]
    assert failed.kind == 'run_failed'
    assert (failed.error_type, failed.message, str(raised.value)) == (error_type.__name__, message, message)
    assert (len(refreshes), sleep.await_count) == (attempts, attempts - 1)


async def test_subscription_limit_body_names_the_window_and_the_reset_in_utc() -> None:
    headers = {'anthropic-ratelimit-unified-reset': '1767225600', 'set-cookie': 'session=secret'}

    sanitized = await _sanitize_response(httpx2.Response(429, json={'error': 'busy'}, headers=headers))

    assert sanitized.json()['error'] == {
        'type': 'rate_limit_error',
        'message': (
            'The Claude subscription limit of the unknown window is reached. The limit resets at 2026-01-01 00:00 UTC.'
        ),
        'details': {'error_code': 'subscription_limit'},
    }
    assert sanitized.headers['retry-after'] == '0'
    assert 'set-cookie' not in sanitized.headers


async def test_rate_limit_without_a_reset_keeps_the_provider_body() -> None:
    sanitized = await _sanitize_response(
        build_claude_error_response(429, 'slow down', retry_after='2', request_id='req_1')
    )

    assert sanitized.json()['error'] == {'type': 'invalid_request_error', 'message': 'slow down'}
    assert (sanitized.headers['retry-after'], sanitized.headers['request-id']) == ('2', 'req_1')


@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        (b'<html>gateway-secret</html>', {'type': 'api_error', 'message': 'Claude API returned a 5xx status'}),
        (
            b'{"error": {"type": "api_error", "message": "key sk-ant-api03-abc", "details": {"error_code": "x"}}}',
            {'type': 'api_error', 'message': 'key [redacted]', 'details': {'error_code': 'x'}},
        ),
    ],
)
async def test_error_bodies_keep_only_sanitized_fields(content: bytes, expected: dict[str, JsonValue]) -> None:
    sanitized = await _sanitize_response(httpx2.Response(502, content=content))

    assert sanitized.json() == {'type': 'error', 'error': expected}


async def test_secrets_are_absent_from_errors_and_the_model_repr(mocker: MockerFixture) -> None:
    mocker.patch(RETRY_SLEEP, new=mocker.AsyncMock())
    message = 'Rejected Bearer sk-ant-oat01-old and sk-ant-ort01-old'

    error, runtime = await _run_ovid([build_claude_error_response(400, message)])

    chain: list[BaseException] = []
    current: BaseException | None = error
    while current is not None:
        chain.append(current)
        current = current.__cause__ or current.__context__
    text = ' '.join(f'{item!s} {item!r}' for item in (*chain, runtime))
    assert error.failure_kind is ProviderFailureKind.INVALID_REQUEST
    assert all(secret not in text for secret in ('sk-ant-oat01-old', 'sk-ant-ort01-old'))


async def test_transport_errors_keep_their_class_without_details() -> None:
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectTimeout('signed-url-secret', request=request)

    transport = _ClaudeTransport(httpx2.MockTransport(fail))
    with pytest.raises(httpx2.ConnectTimeout) as captured:
        await transport.handle_async_request(httpx2.Request('POST', 'https://api.example/v1/messages'))
    await transport.aclose()

    assert str(captured.value) == 'Claude API request failed'
    assert captured.value.__cause__ is None
