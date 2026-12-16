from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any, Self, cast

from fastmcp.client.transports import StdioTransport
from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool, WrapperToolset

from ovid_core.adapters.pydantic_ai._user_content import convert_binary_content_from_pydantic
from ovid_core.credentials.resolvers import CredentialResolver
from ovid_core.errors import AgentConstructionError
from ovid_core.mcp.capability import MCPServerCapability, create_mcp_capability
from ovid_core.mcp.errors import MCPSignInRequiredError
from ovid_core.mcp.models import MCPHTTPTransportConfig, MCPServerConfig, MCPServerInspection
from ovid_core.mcp.oauth import MCPOAuthRecord, build_connection_auth
from ovid_core.mcp.resources import MCPResource, MCPResourcePage, MCPResourceTemplate, MCPResourceTemplatePage
from ovid_core.messages.content import BinaryContent
from ovid_core.oauth.store import TokenStore


async def inspect_mcp_server(
    config: MCPServerConfig,
    *,
    resolver: CredentialResolver | None = None,
    token_store: TokenStore[MCPOAuthRecord] | None = None,
) -> MCPServerInspection:
    source = await create_mcp_capability(config, resolver=resolver, token_store=token_store)
    try:
        toolset = _build_mcp_toolset(source)
        async with toolset:
            discovered = await toolset.list_tools()
    except Exception as error:
        sign_in = _find_sign_in_error(error)
        if sign_in is not None:
            raise sign_in from None
        raise AgentConstructionError('MCP server inspection failed') from None

    included = None if config.include_tools is None else frozenset(config.include_tools)
    names = (tool.name for tool in discovered if included is None or tool.name in included)
    prefix = '' if config.namespace is None else f'{config.namespace}_'
    return MCPServerInspection(id=config.id, tools=tuple(f'{prefix}{name}' for name in names))


def adapt_mcp_capability(source: MCPServerCapability[Any]) -> AbstractCapability[Any]:
    if source.config.exposure == 'hidden':
        return Capability(id=source.id, description=source.description)

    try:
        if not source._connection:
            source._connection.append(_MCPConnection(server_id=source.id, toolset=_build_mcp_toolset(source)))
        connection = cast(_MCPConnection, source._connection[0])
        guarded = _SignInGuardToolset(connection.toolset, server_id=source.id)

        return Capability(
            id=source.id,
            description=source.description,
            defer_loading=source.defer_loading,
            toolsets=(_filter_and_namespace(guarded, source),),
        )
    except Exception:
        raise AgentConstructionError('MCP capability construction failed') from None


@dataclass(kw_only=True)
class _MCPSignInRequired(CapabilityEvent, namespace='ovid', name='mcp_sign_in_required'):
    server_id: str


@dataclass
class _SignInGuardToolset(WrapperToolset[Any]):
    server_id: str
    _needs_sign_in: bool = field(default=False, init=False)
    _reported: bool = field(default=False, init=False)

    async def for_run(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return replace(self, wrapped=await self.wrapped.for_run(ctx))

    async def __aenter__(self) -> Self:
        try:
            await self.wrapped.__aenter__()
        except Exception as error:
            if _find_sign_in_error(error) is None:
                raise
            self._needs_sign_in = True

        return self

    async def __aexit__(self, *args: object) -> bool | None:
        if self._needs_sign_in:
            return None

        return await self.wrapped.__aexit__(*args)

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        if not self._needs_sign_in:
            return await self.wrapped.get_tools(ctx)
        if not self._reported:
            self._reported = True
            await ctx.emit(_MCPSignInRequired(server_id=self.server_id))

        return {}


class _MCPConnection:
    def __init__(self, *, server_id: str, toolset: MCPToolset[Any]) -> None:
        self._server_id = server_id
        self.toolset = toolset

    async def list_resources(self, cursor: str | None) -> MCPResourcePage:
        async def request() -> MCPResourcePage:
            result = await self.toolset.client.list_resources_mcp(cursor=cursor)
            resources = tuple(MCPResource.model_validate(item, from_attributes=True) for item in result.resources)
            return MCPResourcePage(server=self._server_id, resources=resources, next_cursor=result.next_cursor)

        return await self._call(request, empty=MCPResourcePage(server=self._server_id, resources=()))

    async def list_resource_templates(self, cursor: str | None) -> MCPResourceTemplatePage:
        async def request() -> MCPResourceTemplatePage:
            result = await self.toolset.client.list_resource_templates_mcp(cursor=cursor)
            items = result.resource_templates
            templates = tuple(MCPResourceTemplate.model_validate(item, from_attributes=True) for item in items)
            return MCPResourceTemplatePage(server=self._server_id, templates=templates, next_cursor=result.next_cursor)

        return await self._call(request, empty=MCPResourceTemplatePage(server=self._server_id, templates=()))

    async def read_resource(self, uri: str) -> tuple[str | BinaryContent, ...]:
        async def request() -> tuple[str | BinaryContent, ...]:
            contents = await self.toolset.read_resource(uri)
            parts = contents if isinstance(contents, list) else [contents]
            return tuple(
                part if isinstance(part, str) else convert_binary_content_from_pydantic(part) for part in parts
            )

        return await self._call(request, empty=())

    async def _call[Result](self, request: Callable[[], Awaitable[Result]], *, empty: Result) -> Result:
        try:
            async with self.toolset:
                return await request() if self.toolset.capabilities.resources else empty
        except Exception as error:
            sign_in = _find_sign_in_error(error)
            if sign_in is None:
                raise
            raise sign_in from None


def _build_mcp_toolset(source: MCPServerCapability[Any]) -> MCPToolset[Any]:
    transport = source.config.transport
    if isinstance(transport, MCPHTTPTransportConfig):
        store = source._token_store
        auth = (
            None
            if store is None
            else build_connection_auth(source.id, transport, store, client_secret=source._resolved_client_secret)
        )
        return MCPToolset(
            str(transport.url),
            id=source.id,
            headers=_resolve_values(transport.headers.plain, source._resolved_headers),
            auth=auth,
            include_instructions=source.config.include_instructions,
        )

    stdio = StdioTransport(
        command=transport.command,
        args=list(transport.args),
        env=_resolve_values(transport.environment.plain, source._resolved_environment),
        cwd=str(transport.cwd) if transport.cwd is not None else None,
        keep_alive=False,
    )
    return MCPToolset(stdio, id=source.id, include_instructions=source.config.include_instructions)


def _filter_and_namespace(
    toolset: AbstractToolset[Any],
    source: MCPServerCapability[Any],
) -> AbstractToolset[Any]:
    include_tools = source.config.include_tools
    if include_tools is not None:
        included = frozenset(include_tools)

        def include_tool(context: RunContext[Any], tool: ToolDefinition) -> bool:
            del context
            return tool.name in included

        toolset = toolset.filtered(include_tool)
    if source.config.namespace is not None:
        toolset = toolset.prefixed(source.config.namespace)
    if source.config.exposure == 'code':
        toolset = toolset.with_metadata(ovid_mcp_exposure='code')

    return toolset


def _resolve_values(plain: dict[str, str], credentials: tuple[tuple[str, Any], ...]) -> dict[str, str] | None:
    values = dict(plain)
    values.update((name, secret.get_secret_value()) for name, secret in credentials)

    return values or None


def _find_sign_in_error(error: BaseException | None) -> MCPSignInRequiredError | None:
    while error is not None:
        if isinstance(error, MCPSignInRequiredError):
            return error
        error = error.__cause__ or error.__context__

    return None
