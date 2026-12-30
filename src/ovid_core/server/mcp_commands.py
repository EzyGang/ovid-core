import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from ovid_core.adapters.pydantic_ai.mcp import inspect_mcp_server
from ovid_core.authentication.models import (
    AuthenticationSessionRequest,
    AuthenticationSessionStarted,
    SubmitAuthenticationRequest,
)
from ovid_core.credentials.resolvers import CredentialResolver
from ovid_core.errors import AgentRunError, OvidCoreError
from ovid_core.mcp.errors import MCPSignInRequiredError
from ovid_core.mcp.models import MCPExposure, MCPHTTPTransportConfig, MCPServerConfig
from ovid_core.mcp.sign_in import MCPSignInService, MCPTokenStoreFactory
from ovid_core.models import BaseModel
from ovid_core.server.commands import build_command_handler, register_command, wrap_contextless_command
from ovid_core.server.contracts import CommandRegistration


type MCPServerLoader = Callable[[], Awaitable[Sequence[MCPServerConfig]]]
type MCPTransportName = Literal['stdio', 'http']
type MCPConnectionState = Literal['connected', 'failed', 'needs_sign_in']


class MCPServerSummary(BaseModel):
    """`target` is the command or the host, because arguments, paths and queries can contain a secret."""

    id: str = Field(min_length=1)
    transport: MCPTransportName
    target: str = Field(min_length=1)
    exposure: MCPExposure
    oauth: bool


class MCPServerStatus(MCPServerSummary):
    state: MCPConnectionState
    tools: tuple[str, ...] = ()
    error: str | None = None


class MCPServersResult(BaseModel):
    servers: tuple[MCPServerSummary | MCPServerStatus, ...]


class MCPServerRequest(BaseModel):
    server_id: str = Field(min_length=1)


def _describe_sign_in(server_id: str) -> str:
    return f'MCP server {server_id} needs sign-in.'


def build_mcp_commands(
    *,
    load_servers: MCPServerLoader,
    token_stores: MCPTokenStoreFactory,
    credential_resolver: CredentialResolver,
    describe_sign_in: Callable[[str], str] = _describe_sign_in,
    probe_timeout_seconds: float = 15,
) -> tuple[CommandRegistration, ...]:
    """Build the commands that show the configured MCP servers, test them, and sign a user in to them.

    Each command calls `load_servers` again, so it sees a change of the settings.
    `describe_sign_in` gets a server ID and returns the text that tells the user how to sign in.
    """
    servers = _MCPServers(load_servers, token_stores, credential_resolver, describe_sign_in, probe_timeout_seconds)
    return (*_build_status_commands(servers), *_build_sign_in_commands(servers))


@dataclass(frozen=True, slots=True)
class _MCPServers:
    load: MCPServerLoader
    token_stores: MCPTokenStoreFactory
    resolver: CredentialResolver
    describe_sign_in: Callable[[str], str]
    probe_timeout_seconds: float

    async def summarize_all(self) -> MCPServersResult:
        return MCPServersResult(servers=tuple(_build_summary(server) for server in await self.load()))

    async def probe_all(self) -> MCPServersResult:
        return MCPServersResult(servers=tuple(await asyncio.gather(*(self._probe(s) for s in await self.load()))))

    async def probe_one(self, request: MCPServerRequest) -> MCPServerStatus:
        try:
            server = await self.find(request.server_id)
        except AgentRunError as error:
            summary = MCPServerSummary(
                id=request.server_id, transport='stdio', target='not configured', exposure='direct', oauth=False
            )
            return MCPServerStatus(**summary.model_dump(), state='failed', error=str(error))
        return await self._probe(server)

    async def find(self, server_id: str) -> MCPServerConfig:
        servers = await self.load()
        server = next((server for server in servers if server.id == server_id), None)
        if server is None:
            known = ', '.join(server.id for server in servers)
            configured = f'The configured servers are: {known}' if known else 'No MCP server is configured'
            # The client gets the text of an `AgentRunError`, and an `AuthenticationError` reads as a failed login.
            raise AgentRunError(f'MCP server {server_id} is not configured. {configured}.')
        return server

    async def _probe(self, server: MCPServerConfig) -> MCPServerStatus:
        summary = _build_summary(server)
        token_store = self.token_stores(server) if summary.oauth else None
        try:
            async with asyncio.timeout(self.probe_timeout_seconds):
                inspection = await inspect_mcp_server(server, resolver=self.resolver, token_store=token_store)
        except TimeoutError:
            return MCPServerStatus(**summary.model_dump(), state='failed', error='MCP server inspection timed out')
        except MCPSignInRequiredError:
            guidance = self.describe_sign_in(server.id)
            return MCPServerStatus(**summary.model_dump(), state='needs_sign_in', error=guidance)
        except OvidCoreError as error:
            return MCPServerStatus(**summary.model_dump(), state='failed', error=str(error))
        return MCPServerStatus(**summary.model_dump(), state='connected', tools=inspection.tools)


def _build_status_commands(servers: _MCPServers) -> tuple[CommandRegistration, ...]:
    return (
        register_command(
            command_id='mcp-list',
            description='Configured MCP servers',
            handler=wrap_contextless_command(servers.summarize_all),
        ),
        register_command(
            command_id='mcp-status',
            description='Probe every configured MCP server',
            handler=wrap_contextless_command(servers.probe_all),
        ),
        register_command(
            command_id='mcp-debug',
            description='Probe one configured MCP server and list its tools',
            handler=build_command_handler(MCPServerRequest, servers.probe_one),
        ),
    )


def _build_sign_in_commands(servers: _MCPServers) -> tuple[CommandRegistration, ...]:
    service = MCPSignInService(token_stores=servers.token_stores, credential_resolver=servers.resolver)

    async def start(request: MCPServerRequest) -> AuthenticationSessionStarted:
        return await service.start(await servers.find(request.server_id))

    async def cancel(request: AuthenticationSessionRequest) -> MCPServerSummary:
        return _build_summary(await servers.find(await service.cancel(request.session_id)))

    async def sign_out(request: MCPServerRequest) -> MCPServerSummary:
        server = await servers.find(request.server_id)
        await service.sign_out(server)
        return _build_summary(server)

    return (
        register_command(
            command_id='mcp-login-start',
            description='Start the OAuth sign-in of an MCP server',
            handler=build_command_handler(MCPServerRequest, start),
        ),
        register_command(
            command_id='mcp-login-poll',
            description='Poll an MCP sign-in session',
            handler=build_command_handler(
                AuthenticationSessionRequest, lambda request: service.poll(request.session_id)
            ),
        ),
        register_command(
            command_id='mcp-login-submit',
            description='Submit the redirect URL of an MCP sign-in session',
            handler=build_command_handler(
                SubmitAuthenticationRequest, lambda request: service.submit(request.session_id, request.value)
            ),
        ),
        register_command(
            command_id='mcp-login-cancel',
            description='Cancel an MCP sign-in session',
            handler=build_command_handler(AuthenticationSessionRequest, cancel),
        ),
        register_command(
            command_id='mcp-logout',
            description='Remove the saved OAuth tokens of an MCP server',
            handler=build_command_handler(MCPServerRequest, sign_out),
        ),
    )


def _build_summary(server: MCPServerConfig) -> MCPServerSummary:
    transport = server.transport
    if isinstance(transport, MCPHTTPTransportConfig):
        port = '' if transport.url.port is None else f':{transport.url.port}'
        return MCPServerSummary(
            id=server.id,
            transport='http',
            target=f'{transport.url.host}{port}',
            exposure=server.exposure,
            oauth=transport.uses_oauth,
        )
    return MCPServerSummary(
        id=server.id, transport='stdio', target=transport.command, exposure=server.exposure, oauth=False
    )
