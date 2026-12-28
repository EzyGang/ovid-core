import pytest
from pydantic import JsonValue, SecretStr

from ovid_core.authentication import (
    AuthenticationService,
    AuthenticationSessionStarted,
    AuthenticationSessionUpdate,
    AuthenticationStatus,
    ProviderRegistry,
    StoredAPIKeyBinding,
    create_api_key_provider_definition,
)
from ovid_core.authentication.models import AuthenticationResult
from ovid_core.errors import AuthenticationError
from ovid_core.server import allow_parent_process, build_authentication_commands, create_stdio_server
from ovid_core.testing import StdioRequestError, open_stdio_client
from tests.authentication.test_authentication import MemoryStore, build_provider_option


async def test_authentication_commands_sign_in_and_out_of_a_provider() -> None:
    store = MemoryStore[SecretStr]()
    definition = create_api_key_provider_definition(
        options=build_provider_option('openai'), binding=StoredAPIKeyBinding(store)
    )
    service = AuthenticationService(ProviderRegistry((definition,)))
    server = create_stdio_server(
        agents=(), commands=build_authentication_commands(service), authorize=allow_parent_process
    )
    login: JsonValue = {'provider': 'openai', 'flow': 'api-key'}

    async with open_stdio_client(server.run) as client:
        status = AuthenticationStatus.model_validate(await client.run_command('auth-status'))
        assert (status.configured, status.providers[0].flows[0].id) == (False, 'api-key')
        with pytest.raises(AuthenticationError, match='No model provider'):
            await service.get_model_options()
        with pytest.raises(StdioRequestError, match='command_failed'):
            await client.run_command('auth-start', {'provider': 'openai'})

        started = AuthenticationSessionStarted.model_validate(await client.run_command('auth-start', login))
        session: dict[str, JsonValue] = {'session_id': str(started.session_id)}
        assert started.interaction.kind == 'input_requested'
        assert (await service.get_status()).providers[0].state == 'pending'
        polled = AuthenticationSessionUpdate.model_validate(await client.run_command('auth-poll', session))
        assert polled.interaction is None
        cancelled = AuthenticationResult.model_validate(await client.run_command('auth-cancel', session))
        assert not cancelled.status.configured
        with pytest.raises(StdioRequestError, match='authentication_error'):
            await client.run_command('auth-poll', session)

        started = AuthenticationSessionStarted.model_validate(await client.run_command('auth-start', login))
        completed = AuthenticationSessionUpdate.model_validate(
            await client.run_command('auth-submit', {'session_id': str(started.session_id), 'value': 'api-secret'})
        )
        assert completed.interaction is not None and completed.interaction.kind == 'completed'
        assert store.value == SecretStr('api-secret')
        assert await service.is_connected('openai')
        assert [provider.value for provider in (await service.get_model_options()).providers] == ['openai']

        disconnected = AuthenticationResult.model_validate(
            await client.run_command('auth-disconnect', {'provider': 'openai'})
        )
        assert not disconnected.status.configured
        assert store.value is None
