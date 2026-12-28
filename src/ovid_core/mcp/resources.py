from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import Field

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.errors import ToolRetryError
from ovid_core.mcp.capability import MCPServerCapability
from ovid_core.mcp.errors import MCPServerUnavailableError, MCPSignInRequiredError
from ovid_core.messages.content import BinaryContent
from ovid_core.models import BaseModel
from ovid_core.tools.access import CallAccess, ResourceAccess
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolEffect, ToolResult


class _MCPResourceFields(BaseModel):
    name: str
    description: str | None = None
    mime_type: str | None = None


class MCPResource(_MCPResourceFields):
    uri: str
    size: int | None = None


class MCPResourceTemplate(_MCPResourceFields):
    uri_template: str


class MCPResourcePage(BaseModel):
    server: str
    resources: tuple[MCPResource, ...]
    next_cursor: str | None = None


class MCPResourceTemplatePage(BaseModel):
    server: str
    templates: tuple[MCPResourceTemplate, ...]
    next_cursor: str | None = None


class MCPResourceClient(Protocol):
    @abstractmethod
    async def list_resources(self, cursor: str | None) -> MCPResourcePage: ...

    @abstractmethod
    async def list_resource_templates(self, cursor: str | None) -> MCPResourceTemplatePage: ...

    @abstractmethod
    async def read_resource(self, uri: str) -> tuple[str | BinaryContent, ...]: ...


class ListMCPResourcesArgs(BaseModel):
    server: str = Field(min_length=1, description='ID of the MCP server.')
    cursor: str | None = Field(default=None, description='The next_cursor value of the previous page.')


class ReadMCPResourceArgs(BaseModel):
    server: str = Field(min_length=1, description='ID of the MCP server.')
    uri: str = Field(min_length=1, description='URI of the resource.')


class _MCPResourceTool[Deps, Args: ListMCPResourcesArgs | ReadMCPResourceArgs](BaseTool[Deps, Args, ToolResult]):
    result_type = ToolResult
    effect = ToolEffect(kind='read', replay='safe')
    access = CallAccess(complete=True)

    def __init__(self, servers: tuple[MCPServerCapability[Any], ...]) -> None:
        self._servers = {server.id: server for server in servers}

    async def execute(self, context: ToolExecutionContext[Deps], arguments: Args) -> ToolResult:
        server = self._servers.get(arguments.server)
        if server is None:
            raise ToolRetryError(f'Unknown MCP server {arguments.server}. Use one of: {", ".join(self._servers)}')

        try:
            return await self._call(server._connection[0], arguments)
        except (MCPSignInRequiredError, MCPServerUnavailableError) as error:
            return ToolResult(content=str(error))

    @abstractmethod
    async def _call(self, client: MCPResourceClient, arguments: Args) -> ToolResult: ...


class _ListMCPTool[Deps](_MCPResourceTool[Deps, ListMCPResourcesArgs]):
    args_type = ListMCPResourcesArgs

    @property
    @abstractmethod
    def _templates(self) -> bool: ...

    async def _call(self, client: MCPResourceClient, arguments: ListMCPResourcesArgs) -> ToolResult:
        list_page = client.list_resource_templates if self._templates else client.list_resources
        page = await list_page(arguments.cursor)
        return ToolResult(content=page.model_dump(mode='json'))


class ListMCPResourcesTool[Deps](_ListMCPTool[Deps]):
    id = 'list_mcp_resources'
    description = 'List the resources of an MCP server. Pass next_cursor as cursor to get the next page.'
    _templates = False


class ListMCPResourceTemplatesTool[Deps](_ListMCPTool[Deps]):
    id = 'list_mcp_resource_templates'
    description = 'List the resource templates of an MCP server. Pass next_cursor as cursor to get the next page.'
    _templates = True


class ReadMCPResourceTool[Deps](_MCPResourceTool[Deps, ReadMCPResourceArgs]):
    id = 'read_mcp_resource'
    description = 'Read one resource of an MCP server by its URI.'
    args_type = ReadMCPResourceArgs

    async def describe_access(self, context: ToolExecutionContext[Deps], arguments: ReadMCPResourceArgs) -> CallAccess:
        del context
        return CallAccess(complete=True, resources=(ResourceAccess(scheme='mcp', url=arguments.uri),))

    async def _call(self, client: MCPResourceClient, arguments: ReadMCPResourceArgs) -> ToolResult:
        parts = await client.read_resource(arguments.uri)
        text = [part for part in parts if isinstance(part, str)]
        files = tuple(part for part in parts if isinstance(part, BinaryContent))

        return ToolResult(
            content={'server': arguments.server, 'uri': arguments.uri, 'text': text, 'files': len(files)},
            files=files,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MCPResourcesCapability[Deps](BaseCapability[Deps]):
    id: str = field(default='mcp_resources', init=False)
    description: str = field(default='Resources of the connected MCP servers', init=False)
    defer_loading: bool = field(default=True, init=False)
    servers: tuple[MCPServerCapability[Any], ...]
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[Deps](
            instructions=(f'MCP servers: {", ".join(server.id for server in self.servers)}.',),
            tools=(
                ListMCPResourcesTool[Deps](self.servers),
                ListMCPResourceTemplatesTool[Deps](self.servers),
                ReadMCPResourceTool[Deps](self.servers),
            ),
        )
        object.__setattr__(self, 'contributions', contributions)
