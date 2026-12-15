import asyncio
import socket
import time
from collections.abc import AsyncIterator

import httpx2
import pytest
from mcp.shared.auth import OAuthToken
from pydantic import SecretStr, ValidationError

from ovid_core.adapters.pydantic_ai import inspect_mcp_server
from ovid_core.authentication import AuthenticationFlowSession, AuthenticationInteraction
from ovid_core.credentials import EnvironmentCredentialRef, EnvironmentCredentialResolver
from ovid_core.errors import AuthenticationError
from ovid_core.mcp import (
    MCPHTTPTransportConfig,
    MCPOAuthConfig,
    MCPOAuthRecord,
    MCPServerConfig,
    MCPSignInRequiredError,
    MCPValues,
)
from ovid_core.mcp.oauth import MCPTokenStorage
from ovid_core.mcp.sign_in import create_mcp_sign_in_session
from ovid_core.oauth import MemoryTokenStore
from tests.mcp.oauth_server import FakeOAuthServer, serve_fake_oauth_server


_RESOLVER = EnvironmentCredentialResolver({'MCP_CLIENT_SECRET': 'configured-secret', 'MCP_API_KEY': 'api-key'})


@pytest.fixture
async def fake() -> AsyncIterator[FakeOAuthServer]:
    async with serve_fake_oauth_server() as server:
        yield server


def build_config(fake: FakeOAuthServer, server_id: str = 'remote') -> MCPServerConfig:
    return MCPServerConfig(id=server_id, transport=MCPHTTPTransportConfig(url=fake.mcp_url))


async def wait_for_result(session: AuthenticationFlowSession) -> AuthenticationInteraction:
    for _ in range(500):
        interaction = await session.poll()
        if interaction is not None:
            return interaction
        await asyncio.sleep(0.01)
    raise AssertionError('sign-in did not finish')


async def sign_in(fake: FakeOAuthServer, config: MCPServerConfig, store: MemoryTokenStore[MCPOAuthRecord]) -> None:
    session = create_mcp_sign_in_session(config, store, resolver=_RESOLVER)
    interaction = await session.start()
    assert interaction.kind == 'browser_authorization'
    assert interaction.manual_input == 'callback_url'
    async with httpx2.AsyncClient() as client:
        response = await client.get(await fake.authorize(interaction.url))
    assert response.status_code == 200
    assert (await wait_for_result(session)).kind == 'completed'


async def load_record(store: MemoryTokenStore[MCPOAuthRecord]) -> MCPOAuthRecord:
    record = await store.load()
    assert record is not None
    return record


async def test_sign_in_with_loopback_callback_stores_tokens_that_a_connection_uses(fake: FakeOAuthServer) -> None:
    config = build_config(fake)
    store = MemoryTokenStore[MCPOAuthRecord]()

    with pytest.raises(MCPSignInRequiredError) as captured:
        await inspect_mcp_server(config, token_store=store)
    await sign_in(fake, config, store)
    inspection = await inspect_mcp_server(config, token_store=store)

    record = await load_record(store)
    assert str(captured.value) == 'MCP server remote needs sign-in. Ask the user to run /mcp login remote.'
    assert inspection.tools == ('whoami',)
    assert record.access_token is not None
    assert record.access_token.get_secret_value() in fake.access_tokens
    assert record.access_token.get_secret_value() not in repr(record)
    assert fake.grants == ['authorization_code']


async def test_sign_in_with_pasted_url_and_configured_client(fake: FakeOAuthServer) -> None:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    fake.clients['configured'] = {
        'client_id': 'configured',
        'client_secret': 'configured-secret',
        'redirect_uris': [f'http://localhost:{port}/callback'],
    }
    oauth = MCPOAuthConfig(
        client_id='configured',
        client_secret=EnvironmentCredentialRef(variable='MCP_CLIENT_SECRET'),
        scopes=('read',),
        callback_port=port,
    )
    headers = MCPValues(
        plain={'X-Client': 'ovid'}, credentials={'X-Api-Key': EnvironmentCredentialRef(variable='MCP_API_KEY')}
    )
    config = MCPServerConfig(
        id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url, headers=headers, oauth=oauth)
    )
    store = MemoryTokenStore[MCPOAuthRecord]()
    session = create_mcp_sign_in_session(config, store, resolver=_RESOLVER)

    interaction = await session.start()
    assert interaction.kind == 'browser_authorization'
    location = await fake.authorize(interaction.url)
    with pytest.raises(AuthenticationError, match='callback URL does not match'):
        await session.submit(SecretStr(location.replace('localhost', '127.0.0.1')))
    result = await session.submit(SecretStr(location))
    fake.access_tokens.clear()
    inspection = await inspect_mcp_server(config, resolver=_RESOLVER, token_store=store)

    assert result.kind == 'completed'
    assert (await load_record(store)).client_id is None
    assert inspection.tools == ('whoami',)
    assert fake.grants == ['authorization_code', 'refresh_token']


async def test_connection_refreshes_after_expiry_and_after_a_rejected_token(fake: FakeOAuthServer) -> None:
    config = build_config(fake)
    store = MemoryTokenStore[MCPOAuthRecord]()
    await sign_in(fake, config, store)

    await store.save((await load_record(store)).model_copy(update={'expires_at': time.time() - 10}))
    fake.access_tokens.clear()
    expired = await inspect_mcp_server(config, token_store=store)
    fake.access_tokens.clear()
    rejected = await inspect_mcp_server(config, token_store=store)

    assert expired.tools == rejected.tools == ('whoami',)
    assert fake.grants == ['authorization_code', 'refresh_token', 'refresh_token']


async def test_refused_refresh_needs_sign_in_without_secrets_in_the_error(fake: FakeOAuthServer) -> None:
    config = build_config(fake)
    store = MemoryTokenStore[MCPOAuthRecord]()
    await sign_in(fake, config, store)
    record = await load_record(store)
    await store.save(record.model_copy(update={'expires_at': time.time() - 10}))
    fake.refuse_refresh = True

    with pytest.raises(MCPSignInRequiredError) as captured:
        await inspect_mcp_server(config, token_store=store)

    secrets = (record.access_token, record.refresh_token, record.client_secret)
    assert all(secret is not None and secret.get_secret_value() not in repr(captured.value) for secret in secrets)
    assert captured.value.server_id == 'remote'


async def test_servers_with_one_url_keep_their_tokens_apart_and_a_hidden_server_is_probed(
    fake: FakeOAuthServer,
) -> None:
    first = build_config(fake, 'first').model_copy(update={'exposure': 'hidden'})
    second = build_config(fake, 'second')
    first_store, second_store = MemoryTokenStore[MCPOAuthRecord](), MemoryTokenStore[MCPOAuthRecord]()
    await sign_in(fake, first, first_store)

    assert (await inspect_mcp_server(first, token_store=first_store)).tools == ('whoami',)
    with pytest.raises(MCPSignInRequiredError, match='second'):
        await inspect_mcp_server(second, token_store=second_store)


async def test_scope_step_up_needs_sign_in(fake: FakeOAuthServer) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    await sign_in(fake, build_config(fake), store)
    fake.require_scope = True

    with pytest.raises(MCPSignInRequiredError, match='remote'):
        await inspect_mcp_server(build_config(fake), token_store=store)


async def test_record_of_another_url_is_not_sent(fake: FakeOAuthServer) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    await sign_in(fake, build_config(fake), store)
    record = await load_record(store)
    await store.save(record.model_copy(update={'server_url': 'https://other.example.com/mcp'}))

    with pytest.raises(MCPSignInRequiredError):
        await inspect_mcp_server(build_config(fake), token_store=store)


async def test_sign_in_session_reports_failure_cancellation_and_invalid_use(fake: FakeOAuthServer) -> None:
    config = build_config(fake)
    store = MemoryTokenStore[MCPOAuthRecord]()
    unreachable = MCPServerConfig(id='gone', transport=MCPHTTPTransportConfig(url='http://127.0.0.1:9/mcp'))
    cancelled = create_mcp_sign_in_session(config, store, resolver=_RESOLVER)
    rejected = create_mcp_sign_in_session(config, store, resolver=_RESOLVER)

    await cancelled.cancel()
    assert await cancelled.poll() is None
    with pytest.raises(AuthenticationError, match='not waiting'):
        await cancelled.submit(SecretStr('http://localhost/callback?code=x'))
    interaction = await cancelled.start()
    with pytest.raises(AuthenticationError, match='already started'):
        await cancelled.start()
    await cancelled.cancel()
    rejected_interaction = await rejected.start()
    assert rejected_interaction.kind == interaction.kind == 'browser_authorization'
    location = await fake.authorize(rejected_interaction.url)
    failed = await rejected.submit(SecretStr(location.replace('state=', 'state=wrong')))

    assert await cancelled.poll() == await wait_for_result(cancelled)
    assert (await cancelled.poll()).kind == 'failed'
    assert failed.kind == 'failed'
    assert (await create_mcp_sign_in_session(unreachable, store, resolver=_RESOLVER).start()).kind == 'failed'
    assert (await load_record(store)).access_token is None


def test_sign_in_needs_an_oauth_http_server_and_settings_reject_defer_loading() -> None:
    headers = MCPValues(plain={'authorization': 'Bearer static'})
    config = MCPServerConfig(id='static', transport=MCPHTTPTransportConfig(url='https://example.com', headers=headers))

    with pytest.raises(AuthenticationError, match='does not use OAuth sign-in'):
        create_mcp_sign_in_session(config, MemoryTokenStore[MCPOAuthRecord](), resolver=_RESOLVER)
    with pytest.raises(ValidationError, match='exposure'):
        MCPServerConfig.model_validate(
            {'id': 'old', 'transport': {'kind': 'http', 'url': 'https://example.com'}, 'defer_loading': True}
        )


async def test_storage_keeps_the_newer_record_after_a_lost_race() -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    storage = MCPTokenStorage(store, server_url='https://example.com/mcp')
    newer = MCPOAuthRecord(server_url='https://example.com/mcp', access_token=SecretStr('newer'))

    assert await storage.get_tokens() is None
    await store.save(newer)
    await storage.set_tokens(OAuthToken(access_token='older'))

    assert await store.load() == newer
    assert (await storage.get_tokens()) == OAuthToken(access_token='newer')
