import pytest
from pydantic import JsonValue
from pydantic_ai.exceptions import ModelHTTPError

from ovid_core.adapters.pydantic_ai._agent_errors import normalize_run_error
from ovid_core.codex.tokens import CODEX_ERRORS
from ovid_core.errors import AuthenticationError, CredentialError, ProviderLoginError
from ovid_core.server import (
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    ServerErrorResponse,
    allow_parent_process,
    create_stdio_server,
)
from ovid_core.testing import StdioRequestError, open_stdio_client


@pytest.mark.parametrize(
    ('error', 'code', 'message'),
    [
        (CredentialError('credential-secret'), 'credential_error', 'Provider credentials are unavailable'),
        (AuthenticationError('authentication-secret'), 'authentication_error', 'Provider authentication failed'),
        (
            ProviderLoginError('Codex subscription rejected the saved login'),
            'authentication_error',
            'Codex subscription rejected the saved login',
        ),
        (
            CODEX_ERRORS.build_refresh_error(503),
            'authentication_error',
            'The provider cannot be reached. Check the network connection and try again.',
        ),
        (
            normalize_run_error(ModelHTTPError(401, 'model', {'error': 'provider-secret'})),
            'authentication_error',
            'Provider authentication failed',
        ),
        (
            normalize_run_error(ModelHTTPError(503, 'model', {'error': 'provider-secret'})),
            'command_failed',
            'Command execution failed',
        ),
    ],
)
async def test_command_errors_keep_safe_classification_and_connection_usable(
    error: Exception,
    code: str,
    message: str,
) -> None:
    async def run_command(_: RequestContext, __: AuthorizationResult, arguments: JsonValue) -> JsonValue:
        if arguments == 'fail':
            raise error
        return 'recovered'

    server = create_stdio_server(
        agents=(),
        commands=(CommandRegistration(id='state', description='Read state.', handler=run_command),),
        authorize=allow_parent_process,
    )

    async with open_stdio_client(server.run, timeout_seconds=5) as client:
        with pytest.raises(StdioRequestError) as failure:
            await client.run_command('state', 'fail')
        recovered = await client.run_command('state')

    assert failure.value.error == ServerErrorResponse(code=code, message=message)
    assert recovered == 'recovered'
