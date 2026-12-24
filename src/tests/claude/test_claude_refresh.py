import asyncio
import time
from traceback import format_exception

import httpx2
import pytest

from ovid_core.claude import ClaudeAuth, ClaudeOAuthConfig, ClaudeTokens, ClaudeTokenSnapshot, MemoryClaudeTokenStore
from ovid_core.errors import ClaudeAuthError, ErrorCode
from tests.support.claude_oauth import REFRESH_URL, FakeClaudeServer, build_claude_config, build_token_payload
from tests.support.helpers import make_claude_tokens


async def _create_store(tokens: ClaudeTokens) -> MemoryClaudeTokenStore:
    store = MemoryClaudeTokenStore()
    await store.save(tokens)
    return store


async def test_expiring_token_is_refreshed_once_and_rotates_the_refresh_token() -> None:
    server = FakeClaudeServer()
    store = await _create_store(make_claude_tokens(expired=True))
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        first, second = await asyncio.gather(auth._request_tokens(), auth._request_tokens())

    assert first == second
    assert first.refresh_token.get_secret_value() == 'sk-ant-ort01-refreshed'
    assert await store.load() == first
    assert first.expires_at > time.time() + 3000
    assert len(server.requests) == 1
    request = server.requests[0]
    assert request.headers['user-agent'] == 'axios/1.15.2'
    assert request.headers['accept'] == 'application/json, text/plain, */*'
    assert server.get_bodies(REFRESH_URL) == [
        {
            'grant_type': 'refresh_token',
            'client_id': ClaudeOAuthConfig().client_id,
            'refresh_token': 'sk-ant-ort01-old',
            'scope': ' '.join(ClaudeOAuthConfig().refresh_scopes),
        }
    ]


async def test_fresh_token_is_used_without_refresh_and_refresh_keeps_missing_fields() -> None:
    payload = build_token_payload(suffix='forced', identity=False)
    del payload['scope']
    del payload['refresh_token_expires_in']
    server = FakeClaudeServer(refresh=lambda _: httpx2.Response(200, json=payload))
    original = make_claude_tokens().model_copy(update={'refresh_expires_at': 123.0})
    store = await _create_store(original)
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        assert await auth._request_tokens() == original
        forced = await auth._request_tokens(force_refresh=True)
        assert await auth._get_credential_revision() == 2

    assert forced.access_token.get_secret_value() == 'sk-ant-oat01-forced'
    assert (forced.account_id, forced.email, forced.scopes) == (original.account_id, original.email, original.scopes)
    assert forced.refresh_expires_at == 123.0
    assert len(server.requests) == 1


async def test_refresh_without_identity_uses_the_bootstrap_call() -> None:
    server = FakeClaudeServer(refresh=lambda _: httpx2.Response(200, json=build_token_payload(identity=False)))
    store = await _create_store(make_claude_tokens(expired=True, account_id=None))
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        tokens = await auth._request_tokens()

    assert tokens.account_id == 'bootstrap-account'
    assert tokens.organization_id == 'organization-1'
    assert len(server.requests) == 2


async def test_invalid_scope_answer_retries_once_without_scope() -> None:
    answers = iter([httpx2.Response(400, json={'error': 'invalid_scope'})])
    server = FakeClaudeServer(
        refresh=lambda _: next(answers, httpx2.Response(200, json=build_token_payload(suffix='refreshed')))
    )
    store = await _create_store(make_claude_tokens(expired=True))
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        await auth._request_tokens()

    first, second = server.get_bodies(REFRESH_URL)
    assert 'scope' in first
    assert 'scope' not in second


async def test_writer_that_saved_first_wins_without_a_second_refresh() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    replacement = make_claude_tokens(suffix='other-process')

    async def refresh(_: httpx2.Request) -> httpx2.Response:
        started.set()
        await release.wait()
        return httpx2.Response(200, json=build_token_payload(suffix='late'))

    store = await _create_store(make_claude_tokens(expired=True))
    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(refresh)) as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        pending = asyncio.create_task(auth._request_tokens())
        await started.wait()
        await store.save(replacement)
        release.set()
        assert await pending == replacement
        assert await auth._request_tokens() == replacement


async def test_invalid_grant_ends_the_login() -> None:
    server = FakeClaudeServer(refresh=lambda _: httpx2.Response(400, json={'error': 'invalid_grant'}))
    store = await _create_store(make_claude_tokens(expired=True))
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        with pytest.raises(ClaudeAuthError, match=r'^The Claude subscription login ended\. Log in again\.$') as ended:
            await auth._request_tokens()
        with pytest.raises(ClaudeAuthError, match='authentication is required'):
            await auth._request_tokens()

    assert await store.load() is None
    assert 'sk-ant' not in ''.join(format_exception(ended.value))


async def test_invalid_grant_after_another_writer_saved_uses_its_tokens() -> None:
    replacement = make_claude_tokens(suffix='other-process')
    store = await _create_store(make_claude_tokens(expired=True))

    async def refresh(_: httpx2.Request) -> httpx2.Response:
        await store.save(replacement)
        return httpx2.Response(400, json={'error': 'invalid_grant'})

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(refresh)) as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        assert await auth._request_tokens() == replacement

    assert await store.load() == replacement


@pytest.mark.parametrize(
    ('response', 'code'),
    [
        (
            httpx2.Response(400, json={'error': 'invalid_grant', 'error_description': 'account_on_hold'}),
            ErrorCode.PROVIDER_AUTH,
        ),
        (httpx2.Response(400, text='not json'), ErrorCode.PROVIDER_AUTH),
        (httpx2.Response(401), ErrorCode.PROVIDER_AUTH),
        (httpx2.Response(429), ErrorCode.PROVIDER_UNAVAILABLE),
        (httpx2.Response(503, json={'error': 'invalid_grant'}), ErrorCode.PROVIDER_UNAVAILABLE),
        (httpx2.Response(200, json={'access_token': 'sk-ant-oat01-partial'}), ErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
async def test_failed_refresh_of_an_expired_token_keeps_the_stored_tokens(
    response: httpx2.Response, code: ErrorCode
) -> None:
    server = FakeClaudeServer(refresh=lambda _: response)
    original = make_claude_tokens().model_copy(update={'expires_at': time.time() - 1})
    store = await _create_store(original)
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        with pytest.raises(ClaudeAuthError, match='Claude token refresh failed') as failure:
            await auth._request_tokens()
        assert await auth.is_login_rejected() == (code is ErrorCode.PROVIDER_AUTH)

    assert failure.value.code is code
    assert await store.load() == original
    assert 'sk-ant' not in ''.join(format_exception(failure.value))


def test_token_values_stay_out_of_the_model_representation() -> None:
    tokens = make_claude_tokens()

    assert 'sk-ant' not in repr(tokens)
    assert 'sk-ant' not in repr(ClaudeTokenSnapshot(revision=1, tokens=tokens))
    assert 'sk-ant' not in str(tokens.model_dump())
