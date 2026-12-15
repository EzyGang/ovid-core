import asyncio
from dataclasses import dataclass, field
from typing import Any

from pydantic import SecretStr

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.credentials.models import CredentialRef
from ovid_core.credentials.resolvers import CredentialResolver
from ovid_core.errors import CredentialError
from ovid_core.mcp.models import MCPHTTPTransportConfig, MCPServerConfig, MCPValues
from ovid_core.mcp.oauth import MCPOAuthRecord
from ovid_core.oauth.store import TokenStore


type ResolvedValues = tuple[tuple[str, SecretStr], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class MCPServerCapability[Deps](BaseCapability[Deps]):
    config: MCPServerConfig
    _resolved_environment: ResolvedValues = field(default=(), repr=False)
    _resolved_headers: ResolvedValues = field(default=(), repr=False)
    _resolved_client_secret: SecretStr | None = field(default=None, repr=False)
    _token_store: TokenStore[MCPOAuthRecord] | None = field(default=None, repr=False, compare=False)
    # The adapter keeps one connection here, so every agent and the resource tools share one session.
    _connection: list[Any] = field(default_factory=list, init=False, repr=False, compare=False)
    contributions: CapabilityContributions[Deps] = field(
        default=CapabilityContributions(),
        init=False,
        repr=False,
    )


async def create_mcp_capability[Deps](
    config: MCPServerConfig,
    *,
    resolver: CredentialResolver | None = None,
    token_store: TokenStore[MCPOAuthRecord] | None = None,
) -> MCPServerCapability[Deps]:
    transport = config.transport
    uses_oauth = isinstance(transport, MCPHTTPTransportConfig) and transport.uses_oauth
    if isinstance(transport, MCPHTTPTransportConfig):
        environment, headers = MCPValues(), transport.headers
        oauth_secret = transport.oauth.client_secret if uses_oauth else None
    else:
        environment, headers, oauth_secret = transport.environment, MCPValues(), None
    resolved_environment, resolved_headers, resolved_secret = await asyncio.gather(
        resolve_credentials(environment.credentials, resolver),
        resolve_credentials(headers.credentials, resolver),
        resolve_credentials({} if oauth_secret is None else {'client_secret': oauth_secret}, resolver),
    )

    return MCPServerCapability(
        id=config.id,
        description=config.description,
        defer_loading=config.exposure == 'deferred',
        config=config,
        _resolved_environment=resolved_environment,
        _resolved_headers=resolved_headers,
        _resolved_client_secret=next((value for _, value in resolved_secret), None),
        _token_store=token_store if uses_oauth else None,
    )


async def resolve_credentials(
    references: dict[str, CredentialRef],
    resolver: CredentialResolver | None,
) -> ResolvedValues:
    if not references:
        return ()
    if resolver is None:
        raise CredentialError('MCP credential values require a credential resolver')

    names = tuple(references)
    values = await asyncio.gather(*(resolver.resolve(references[name]) for name in names))

    return tuple(zip(names, values, strict=True))
