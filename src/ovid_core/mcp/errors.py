from ovid_core.errors import ErrorCode, OvidCoreError


class MCPSignInRequiredError(OvidCoreError):
    code = ErrorCode.PROVIDER_AUTH

    def __init__(self, server_id: str) -> None:
        super().__init__(f'MCP server {server_id} needs sign-in. Ask the user to run /mcp login {server_id}.')
        self.server_id = server_id
