import asyncio
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest

from ovid_core.claude import ClaudeAuth, ClaudeOAuthConfig, MemoryClaudeTokenStore
from ovid_core.errors import ClaudeAuthError, ClaudeLoginRejectedError
from tests.support.claude_oauth import (
    API_BASE_URL,
    TOKEN_URL,
    FakeClaudeServer,
    build_claude_config,
    build_token_payload,
)


def _parse_query(url: str) -> dict[str, str]:
    return {key: values[0] for key, values in parse_qs(urlsplit(url).query).items()}


async def _send_callback(url: str, **params: str) -> httpx2.Response:
    redirect = urlsplit(url)
    async with httpx2.AsyncClient(trust_env=False) as client:
        return await client.get(redirect._replace(netloc=f'127.0.0.1:{redirect.port}').geturl(), params=params)


def test_default_config_matches_the_claude_code_client() -> None:
    config = ClaudeOAuthConfig()

    assert config.callback_ports == (54545, 0)
    assert config.scopes == (
        'org:create_api_key',
        'user:profile',
        'user:inference',
        'user:sessions:claude_code',
        'user:mcp_servers',
        'user:file_upload',
    )
    assert config.refresh_scopes[-1] == 'user:plugins'
    assert 'org:create_api_key' not in config.refresh_scopes


async def test_browser_login_exchanges_the_code_and_stores_identity() -> None:
    server = FakeClaudeServer()
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_browser_login()
        query = _parse_query(login.authorization_url)
        waiting = asyncio.create_task(login.wait())
        response = await _send_callback(login.redirect_uri, code='authorization-code', state=query['state'])
        await waiting

    assert response.status_code == 200
    assert login.authorization_url.startswith('https://claude.ai/oauth/authorize?')
    assert query.keys() == {
        'code',
        'client_id',
        'response_type',
        'redirect_uri',
        'scope',
        'code_challenge',
        'code_challenge_method',
        'state',
    }
    assert query['code'] == 'true'
    assert query['response_type'] == 'code'
    assert query['code_challenge_method'] == 'S256'
    assert query['scope'] == ' '.join(ClaudeOAuthConfig().scopes)
    assert query['redirect_uri'] == login.redirect_uri
    assert urlsplit(login.redirect_uri).path == '/callback'
    assert urlsplit(login.redirect_uri).hostname == 'localhost'
    exchange = server.get_bodies(TOKEN_URL)
    assert exchange == [
        {
            'grant_type': 'authorization_code',
            'client_id': ClaudeOAuthConfig().client_id,
            'code': 'authorization-code',
            'state': query['state'],
            'redirect_uri': login.redirect_uri,
            'code_verifier': exchange[0]['code_verifier'],
        }
    ]
    assert exchange[0]['code_verifier'] != query['state']
    assert server.requests[0].headers['content-type'] == 'application/json'
    assert 'claude' not in server.requests[0].headers['user-agent']
    tokens = await store.load()
    assert tokens is not None
    assert tokens.access_token.get_secret_value() == 'sk-ant-oat01-new'
    assert (tokens.account_id, tokens.email) == ('account-1', 'user@example.com')
    assert (tokens.organization_id, tokens.organization_name) == ('organization-1', 'Organization')
    assert tokens.scopes == ('user:inference', 'user:profile')
    assert tokens.refresh_expires_at is not None
    assert len(server.requests) == 1


async def test_callback_with_a_wrong_state_rejects_the_login_and_stores_nothing() -> None:
    server = FakeClaudeServer()
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_browser_login()
        waiting = asyncio.create_task(login.wait())
        response = await _send_callback(login.redirect_uri, code='authorization-code', state='other-state')
        with pytest.raises(ClaudeLoginRejectedError, match='rejected'):
            await waiting

    assert response.status_code == 400
    assert server.requests == []
    assert await store.load_snapshot() == await MemoryClaudeTokenStore().load_snapshot()


async def test_missing_identity_comes_from_the_bootstrap_call() -> None:
    server = FakeClaudeServer(token=lambda _: httpx2.Response(200, json=build_token_payload(identity=False)))
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_code_login()
        waiting = asyncio.create_task(login.wait())
        await login.submit('authorization-code')
        await waiting

    bootstrap = server.requests[1]
    assert str(bootstrap.url) == f'{API_BASE_URL}/api/claude_cli/bootstrap?entrypoint=cli&model=claude-opus-4-8'
    assert bootstrap.headers['authorization'] == 'Bearer sk-ant-oat01-new'
    assert bootstrap.headers['user-agent'].startswith('claude-code/')
    assert bootstrap.headers['anthropic-beta'] == 'oauth-2025-04-20'
    assert bootstrap.headers['accept'] == 'application/json, text/plain, */*'
    tokens = await store.load()
    assert tokens is not None
    assert (tokens.account_id, tokens.email) == ('bootstrap-account', 'bootstrap@example.com')
    assert (tokens.organization_id, tokens.organization_name) == ('bootstrap-organization', 'Bootstrap')


@pytest.mark.parametrize(
    'bootstrap',
    [httpx2.Response(500), httpx2.Response(200, json={}), httpx2.Response(200, text='not json')],
)
async def test_failed_bootstrap_leaves_identity_empty(bootstrap: httpx2.Response) -> None:
    server = FakeClaudeServer(
        token=lambda _: httpx2.Response(200, json=build_token_payload(identity=False)),
        bootstrap=lambda _: bootstrap,
    )
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_code_login()
        waiting = asyncio.create_task(login.wait())
        await login.submit('authorization-code')
        await waiting

    tokens = await store.load()
    assert tokens is not None
    assert (tokens.account_id, tokens.email, tokens.organization_id) == (None, None, None)


@pytest.mark.parametrize(
    ('response', 'message'),
    [(httpx2.Response(400), 'status 400'), (httpx2.Response(200, json={'access_token': 'x'}), 'exchange failed')],
)
async def test_failed_exchange_raises_and_stores_nothing(response: httpx2.Response, message: str) -> None:
    server = FakeClaudeServer(token=lambda _: response)
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_code_login()
        waiting = asyncio.create_task(login.wait())
        await login.submit('authorization-code')
        with pytest.raises(ClaudeAuthError, match=message):
            await waiting

    assert await store.load() is None


async def test_one_login_runs_at_a_time() -> None:
    async with ClaudeAuth.create_ephemeral(config=build_claude_config()) as auth:
        login = await auth.start_code_login()
        with pytest.raises(ClaudeAuthError, match='A Claude login is already in progress'):
            await auth.start_browser_login()
        await login.cancel()
        assert auth.config.login_timeout_seconds == 5
