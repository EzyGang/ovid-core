from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from functools import cached_property, partial
from typing import Any

import pytest
from pydantic import JsonValue

from ovid_core.credentials import EnvironmentCredentialResolver
from ovid_core.mcp import MCPHTTPTransportConfig, MCPOAuthRecord, MCPServerConfig, MCPStdioTransportConfig, MCPValues
from ovid_core.oauth import MemoryTokenStore
from ovid_core.server import CommandRegistration, allow_parent_process, build_mcp_commands, create_stdio_server
from ovid_core.testing import StdioClient, StdioRequestError, open_stdio_client
from tests.mcp.oauth_server import FakeOAuthServer, serve_fake_oauth_server


_LOCAL = MCPServerConfig(id='local', transport=MCPStdioTransportConfig(command='missing-mcp-server'), exposure='code')
_STATIC = MCPServerConfig(
    id='static',
    transport=MCPHTTPTransportConfig(
        url='https://example.com/private?token=hidden', headers=MCPValues(plain={'authorization': 'Bearer x'})
    ),
    exposure='deferred',
)


class _Settings:
    """The settings of an application that can change while the server runs."""

    def __init__(self, *servers: MCPServerConfig) -> None:
        self.servers: Sequence[MCPServerConfig] = servers

    @cached_property
    def stores(self) -> dict[str, MemoryTokenStore[MCPOAuthRecord]]:
        return {server.id: MemoryTokenStore() for server in self.servers}

    async def load(self) -> Sequence[MCPServerConfig]:
        return self.servers


@pytest.fixture
async def fake() -> AsyncIterator[FakeOAuthServer]:
    async with serve_fake_oauth_server() as server:
        yield server


@asynccontextmanager
async def open_client(
    settings: _Settings, build: Callable[..., tuple[CommandRegistration, ...]] = build_mcp_commands
) -> AsyncGenerator[StdioClient]:
    commands = build(
        load_servers=settings.load,
        token_stores=lambda server: settings.stores[server.id],
        credential_resolver=EnvironmentCredentialResolver({}),
    )
    server = create_stdio_server(agents=(), commands=commands, authorize=allow_parent_process)
    async with open_stdio_client(server.run) as client:
        yield client


async def run(client: StdioClient, command_id: str, arguments: JsonValue = None) -> dict[str, Any]:
    result = await client.run_command(command_id, arguments)
    assert isinstance(result, dict)
    return result


async def test_the_list_shows_safe_targets_and_follows_the_settings() -> None:
    hosted = MCPServerConfig(
        id='hosted', transport=MCPHTTPTransportConfig(url='https://mcp.example.com:8443/mcp'), exposure='hidden'
    )
    settings = _Settings(_LOCAL, _STATIC, hosted)

    async with open_client(settings) as client:
        listed = await run(client, 'mcp-list')
        settings.servers = ()
        changed = await run(client, 'mcp-list')

    assert listed['servers'] == [
        {'id': 'local', 'transport': 'stdio', 'target': 'missing-mcp-server', 'exposure': 'code', 'oauth': False},
        {'id': 'static', 'transport': 'http', 'target': 'example.com:443', 'exposure': 'deferred', 'oauth': False},
        {'id': 'hosted', 'transport': 'http', 'target': 'mcp.example.com:8443', 'exposure': 'hidden', 'oauth': True},
    ]
    assert changed == {'servers': []}


async def test_a_sign_in_connects_a_server_and_a_sign_out_removes_its_tokens(fake: FakeOAuthServer) -> None:
    remote = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    settings, server = _Settings(_LOCAL, remote), {'server_id': 'remote'}

    async with open_client(settings) as client:
        before = (await run(client, 'mcp-status'))['servers']
        first = await run(client, 'mcp-login-start', server)
        started = await run(client, 'mcp-login-start', server)
        with pytest.raises(StdioRequestError, match='authentication_error'):
            await run(client, 'mcp-login-poll', {'session_id': first['session_id']})
        session = {'session_id': started['session_id']}
        assert (await run(client, 'mcp-login-poll', session)) == {'interaction': None}
        redirect = await fake.authorize(started['interaction']['url'])
        ended = await run(client, 'mcp-login-submit', {**session, 'value': redirect})
        connected = await run(client, 'mcp-debug', server)
        signed_out = await run(client, 'mcp-logout', server)

    assert [(status['id'], status['state'], status['error']) for status in before] == [
        ('local', 'failed', 'MCP server inspection failed: the command or its working folder does not exist'),
        ('remote', 'needs_sign_in', 'MCP server remote needs sign-in.'),
    ]
    assert ended == {'interaction': {'kind': 'completed'}}
    assert (connected['state'], connected['tools']) == ('connected', ['whoami'])
    assert (signed_out['id'], signed_out['oauth']) == ('remote', True)
    assert await settings.stores['remote'].load() is None


async def test_a_cancel_names_the_server_and_a_server_without_oauth_has_no_sign_in(fake: FakeOAuthServer) -> None:
    remote = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    build = partial(build_mcp_commands, describe_sign_in=lambda server_id: f'Open {server_id}.')

    async with open_client(_Settings(_STATIC, remote), build) as client:
        needed = await run(client, 'mcp-debug', {'server_id': 'remote'})
        started = await run(client, 'mcp-login-start', {'server_id': 'remote'})
        cancelled = await run(client, 'mcp-login-cancel', {'session_id': started['session_id']})
        with pytest.raises(StdioRequestError, match='authentication_error'):
            await run(client, 'mcp-login-start', {'server_id': 'static'})

    assert needed['error'] == 'Open remote.'
    assert cancelled['id'] == 'remote'


@pytest.mark.parametrize(
    ('servers', 'known'),
    [
        ((_LOCAL, _STATIC), 'The configured servers are: local, static.'),
        ((), 'No MCP server is configured.'),
    ],
)
async def test_an_unknown_server_is_no_failed_login_and_the_error_names_the_configured_servers(
    servers: tuple[MCPServerConfig, ...], known: str
) -> None:
    async with open_client(_Settings(*servers)) as client:
        for command_id in ('mcp-login-start', 'mcp-logout'):
            with pytest.raises(StdioRequestError) as error:
                await run(client, command_id, {'server_id': 'sentri'})
            assert str(error.value) == f'command_failed: MCP server sentri is not configured. {known}'
        probed = await run(client, 'mcp-debug', {'server_id': 'sentri'})

    assert (probed['state'], probed['error']) == ('failed', f'MCP server sentri is not configured. {known}')


async def test_a_probe_ends_after_its_time_limit() -> None:
    async with open_client(_Settings(_LOCAL), partial(build_mcp_commands, probe_timeout_seconds=0)) as client:
        [status] = (await run(client, 'mcp-status'))['servers']

    assert (status['state'], status['error']) == ('failed', 'MCP server inspection timed out')
