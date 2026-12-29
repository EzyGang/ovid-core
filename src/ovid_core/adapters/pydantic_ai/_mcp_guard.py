import errno
from dataclasses import dataclass, field, replace
from typing import Any, Self

import httpx2
from mcp import MCPError
from mcp.types import CONNECTION_CLOSED
from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import ToolReturn, ToolReturnContent
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool, WrapperToolset

from ovid_core.adapters.pydantic_ai._provider_errors import find_chained_error
from ovid_core.mcp.errors import MCPServerUnavailableError, MCPSignInRequiredError


type MCPConnectionError = MCPSignInRequiredError | MCPServerUnavailableError


def find_connection_error(error: Exception, *, server_id: str) -> MCPConnectionError | None:
    """Return why the server cannot be used, or `None` for an error of a server that still answers.

    The text of the original error can hold a URL, a path or server text, so the reason uses only fixed words.
    """
    sign_in = find_chained_error(error, MCPSignInRequiredError)
    if sign_in is not None:
        return sign_in
    protocol = find_chained_error(error, MCPError)
    if protocol is not None:
        closed = protocol.code == CONNECTION_CLOSED
        return MCPServerUnavailableError(server_id, 'the connection closed') if closed else None

    system = find_chained_error(error, OSError)
    if system is not None and system.errno in (errno.EACCES, errno.ENOEXEC):
        return MCPServerUnavailableError(server_id, 'the command is not executable')

    reasons: tuple[tuple[type[Exception], str], ...] = (
        (TimeoutError, 'the server did not answer in time'),
        (httpx2.TimeoutException, 'the server did not answer in time'),
        (FileNotFoundError, 'the command or its working folder does not exist'),
        (OSError, 'the connection failed'),
        (httpx2.HTTPError, 'the connection failed'),
    )
    reason = next((reason for kind, reason in reasons if find_chained_error(error, kind) is not None), None)
    return None if reason is None else MCPServerUnavailableError(server_id, reason)


def build_start_error(error: Exception, *, server_id: str) -> MCPConnectionError:
    found = find_connection_error(error, server_id=server_id)
    return found or MCPServerUnavailableError(server_id, 'the server gave an error at the start')


@dataclass(kw_only=True)
class _MCPSignInRequired(CapabilityEvent, namespace='ovid', name='mcp_sign_in_required'):
    server_id: str


@dataclass(kw_only=True)
class _MCPServerUnavailable(CapabilityEvent, namespace='ovid', name='mcp_server_unavailable'):
    server_id: str
    reason: str


@dataclass
class MCPGuardToolset(WrapperToolset[Any]):
    """Keep a run alive without the tools of a server that does not start, and report that server once."""

    server_id: str
    _entered: bool = field(default=False, init=False)
    _failure: MCPConnectionError | None = field(default=None, init=False)
    _reported: bool = field(default=False, init=False)

    async def for_run(self, ctx: RunContext[Any]) -> AbstractToolset[Any]:
        return replace(self, wrapped=await self.wrapped.for_run(ctx))

    async def __aenter__(self) -> Self:
        try:
            await self.wrapped.__aenter__()
        except Exception as error:
            self._failure = build_start_error(error, server_id=self.server_id)
        else:
            self._entered = True

        return self

    async def __aexit__(self, *args: object) -> bool | None:
        return await self.wrapped.__aexit__(*args) if self._entered else None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        if self._failure is None:
            try:
                return await self.wrapped.get_tools(ctx)
            except Exception as error:
                self._failure = build_start_error(error, server_id=self.server_id)
        if not self._reported:
            self._reported = True
            await ctx.emit(
                _MCPServerUnavailable(server_id=self.server_id, reason=self._failure.reason)
                if isinstance(self._failure, MCPServerUnavailableError)
                else _MCPSignInRequired(server_id=self.server_id)
            )

        return {}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> ToolReturnContent | ToolReturn[Any]:
        try:
            return await self.wrapped.call_tool(name, tool_args, ctx, tool)
        except Exception as error:
            failure = find_connection_error(error, server_id=self.server_id)
            if failure is None:
                raise
            # A retry cannot repair the connection, and too many retries stop the run.
            raise ToolFailed(str(failure)) from None
