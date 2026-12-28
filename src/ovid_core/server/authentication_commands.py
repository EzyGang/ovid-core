from collections.abc import Awaitable

from ovid_core.authentication.models import (
    AuthenticationResult,
    AuthenticationSessionRequest,
    AuthenticationStatus,
    ProviderRequest,
    StartAuthenticationRequest,
    SubmitAuthenticationRequest,
)
from ovid_core.authentication.service import AuthenticationService
from ovid_core.server.commands import build_command_handler, register_command, wrap_contextless_command
from ovid_core.server.contracts import CommandRegistration


def build_authentication_commands(service: AuthenticationService) -> tuple[CommandRegistration, ...]:
    """Build the commands that sign a user in to the model providers of the service and out of them."""
    return (
        register_command(
            command_id='auth-status',
            description='Available providers and saved authentication state',
            handler=wrap_contextless_command(service.get_status),
        ),
        register_command(
            command_id='auth-start',
            description='Start a provider authentication flow',
            handler=build_command_handler(
                StartAuthenticationRequest, lambda request: service.start(request.provider, request.flow)
            ),
        ),
        register_command(
            command_id='auth-poll',
            description='Poll a provider authentication session',
            handler=build_command_handler(
                AuthenticationSessionRequest, lambda request: service.poll(request.session_id)
            ),
        ),
        register_command(
            command_id='auth-submit',
            description='Submit provider authentication input',
            handler=build_command_handler(
                SubmitAuthenticationRequest, lambda request: service.submit(request.session_id, request.value)
            ),
        ),
        register_command(
            command_id='auth-cancel',
            description='Cancel a provider authentication session',
            handler=build_command_handler(
                AuthenticationSessionRequest, lambda request: _build_result(service.cancel(request.session_id))
            ),
        ),
        register_command(
            command_id='auth-disconnect',
            description='Remove saved authentication for a provider',
            handler=build_command_handler(
                ProviderRequest, lambda request: _build_result(service.disconnect(request.provider))
            ),
        ),
    )


async def _build_result(status: Awaitable[AuthenticationStatus]) -> AuthenticationResult:
    return AuthenticationResult(status=await status)
