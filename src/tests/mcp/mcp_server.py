import asyncio
import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError


server = MCPServer('ovid-core-test')


@server.tool(description='Report whether the configured credential reached the server.')
def credential_loaded() -> bool:
    return os.environ.get('MCP_TEST_SECRET') == 'mcp-secret'


@server.tool(description='Tool excluded by the client configuration.')
def excluded() -> bool:
    return True


@server.tool(description='End the server process.')
def stop_server() -> None:
    os._exit(1)


@server.tool(description='Fail with the configured credential in the text.')
def fail_with_credential() -> str:
    raise ToolError(f'The token {os.environ["MCP_TEST_SECRET"]} is expired')


@server.tool(description='Wait until the client cancels the call.')
async def wait_forever() -> None:
    Path(os.environ['MCP_MARKER']).write_text('started', encoding='utf-8')
    await asyncio.Event().wait()


if __name__ == '__main__':
    server.run(transport='stdio')
