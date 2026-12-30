import asyncio
import socket
import time
from collections.abc import AsyncIterator
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import inspect_mcp_server
from ovid_core.credentials import EnvironmentCredentialResolver
from ovid_core.errors import AgentConstructionError
from ovid_core.mcp import MCPHTTPTransportConfig, MCPOAuthConfig, MCPOAuthRecord, MCPServerConfig
from ovid_core.mcp.sign_in import create_mcp_sign_in_session
from ovid_core.oauth import MemoryTokenStore
from tests.mcp.oauth_server import FakeOAuthServer, serve_fake_oauth_server


_RESOLVER = EnvironmentCredentialResolver({})


@pytest.fixture
async def fake() -> AsyncIterator[FakeOAuthServer]:
    async with serve_fake_oauth_server() as server:
        yield server


def _build_config(fake: FakeOAuthServer, *, callback_port: int | None = None) -> MCPServerConfig:
    oauth = MCPOAuthConfig(callback_port=callback_port)
    return MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url, oauth=oauth))


async def _create_expired_store(fake: FakeOAuthServer) -> MemoryTokenStore[MCPOAuthRecord]:
    fake.clients['client'] = {'client_id': 'client', 'client_secret': 'secret'}
    fake.refresh_tokens.add('refresh-old')
    store = MemoryTokenStore[MCPOAuthRecord]()
    await store.save(
        MCPOAuthRecord(
            server_url=fake.mcp_url,
            access_token=SecretStr('access-old'),
            refresh_token=SecretStr('refresh-old'),
            expires_at=time.time() - 10,
            client_id='client',
            client_secret=SecretStr('secret'),
            token_endpoint_auth_method='client_secret_post',
            redirect_uris=('http://localhost/callback',),
        )
    )
    return store


@pytest.mark.parametrize('sender', ['browser', 'pasted_url'])
async def test_cancel_during_the_code_exchange_ends_at_once_and_frees_the_callback_port(
    fake: FakeOAuthServer, sender: str
) -> None:
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        config = _build_config(fake, callback_port=probe.getsockname()[1])
    store = MemoryTokenStore[MCPOAuthRecord]()
    session = create_mcp_sign_in_session(config, store, resolver=_RESOLVER)
    interaction = await session.start()
    assert interaction.kind == 'browser_authorization'
    location = await fake.authorize(interaction.url)
    fake.can_answer_token.clear()
    port = urlsplit(parse_qs(urlsplit(interaction.url).query)['redirect_uri'][0]).port or 0

    async with httpx2.AsyncClient() as client, asyncio.timeout(4):
        with socket.create_connection(('127.0.0.1', port)):
            answer = client.get(location) if sender == 'browser' else session.submit(SecretStr(location))
            sending = asyncio.create_task(answer)
            await fake.token_requested.wait()
            if sender == 'pasted_url':
                sending.cancel()
                await asyncio.wait({sending})
            await session.cancel()
            await asyncio.wait({sending})
        following = create_mcp_sign_in_session(config, store, resolver=_RESOLVER)
        assert (await following.start()).kind == 'browser_authorization'
        await following.cancel()


async def test_cancelled_run_keeps_the_token_of_an_accepted_refresh(fake: FakeOAuthServer) -> None:
    store = await _create_expired_store(fake)
    fake.can_answer_token.clear()
    run = asyncio.create_task(inspect_mcp_server(_build_config(fake), token_store=store))
    await fake.token_requested.wait()

    run.cancel()
    await asyncio.sleep(0.05)
    fake.can_answer_token.set()
    with pytest.raises(asyncio.CancelledError):
        await run

    record = await store.load()
    assert record is not None
    assert record.refresh_token is not None
    assert record.refresh_token.get_secret_value() in fake.refresh_tokens
    assert (await inspect_mcp_server(_build_config(fake), token_store=store)).tools == ('whoami',)


async def test_refused_refresh_uses_the_token_that_another_process_saved(fake: FakeOAuthServer) -> None:
    store = await _create_expired_store(fake)
    stale = await store.load()
    assert stale is not None
    other = MemoryTokenStore[MCPOAuthRecord]()
    await other.save(stale)
    await inspect_mcp_server(_build_config(fake), token_store=other)
    newer = await other.load()
    assert newer is not None
    fake.before_refusal = lambda: store.save(newer)

    assert (await inspect_mcp_server(_build_config(fake), token_store=store)).tools == ('whoami',)
    assert await store.load() == newer


async def test_refresh_without_an_answer_ends_after_the_time_limit(
    fake: FakeOAuthServer, mocker: MockerFixture
) -> None:
    mocker.patch('ovid_core.mcp.oauth.REFRESH_TIMEOUT_SECONDS', 0.1)
    store = await _create_expired_store(fake)
    before = await store.load_snapshot()
    fake.can_answer_token.clear()

    async with asyncio.timeout(4):
        with pytest.raises(AgentConstructionError, match='MCP server inspection failed'):
            await inspect_mcp_server(_build_config(fake), token_store=store)

    assert await store.load_snapshot() == before
