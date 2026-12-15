import logging
from collections.abc import Callable
from typing import cast

import httpx2
import pytest
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model, ModelRequestParameters
from pytest_mock import MockerFixture

from ovid_core.claude import ClaudeAuth, MemoryClaudeTokenStore
from ovid_core.config import ModelConfig
from ovid_core.errors import ClaudeAuthError
from tests.support.claude_api import build_message_stream_response, build_text_block, open_claude_factory
from tests.support.claude_oauth import FakeClaudeServer, build_claude_config
from tests.support.helpers import make_claude_tokens


def _fail_to_connect(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError('token endpoint unreachable', request=request)


@pytest.mark.parametrize('refresh', [lambda _: httpx2.Response(503), _fail_to_connect])
async def test_failed_early_refresh_sends_the_current_token_and_waits_ten_seconds(
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
    refresh: Callable[[httpx2.Request], httpx2.Response],
) -> None:
    caplog.set_level(logging.DEBUG)
    clock = mocker.patch('ovid_core.oauth.refresh.time')
    oauth_requests: list[httpx2.Request] = []
    backend_requests: list[httpx2.Request] = []
    refresh_counts: list[int] = []

    def handle_oauth_request(request: httpx2.Request) -> httpx2.Response:
        oauth_requests.append(request)
        return refresh(request)

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        backend_requests.append(request)
        return build_message_stream_response(build_text_block('done'))

    config = ModelConfig(provider='claude-subscription', model='claude-sonnet-5')
    async with open_claude_factory(
        handle_backend_request, tokens=make_claude_tokens(expired=True), oauth=handle_oauth_request
    ) as (factory, _store):
        runtime = cast(Model, (await factory.build(model_id='claude', config=config)).runtime)
        async with runtime:
            for now in (100.0, 109.9, 110.0):
                clock.monotonic.return_value = now
                await runtime.request([ModelRequest.user_text_prompt('Hi')], None, ModelRequestParameters())
                refresh_counts.append(len(oauth_requests))

    assert refresh_counts == [1, 1, 2]
    assert {request.headers['authorization'] for request in backend_requests} == {'Bearer sk-ant-oat01-old'}
    assert 'sk-ant' not in caplog.text


async def test_forced_refresh_after_a_failed_early_refresh_raises() -> None:
    server = FakeClaudeServer(refresh=lambda _: httpx2.Response(503))
    store = MemoryClaudeTokenStore()
    await store.save(make_claude_tokens(expired=True))
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        await auth._request_tokens()
        with pytest.raises(ClaudeAuthError, match='status 503'):
            await auth._request_tokens(force_refresh=True)

    assert len(server.requests) == 2
