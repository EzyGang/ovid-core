import asyncio

import pytest
from pytest_mock import MockerFixture

from ovid_core.authentication import ProviderDefinition, ProviderRegistry
from ovid_core.authentication.contracts import ProviderModelLoader
from ovid_core.errors import ClaudeAuthError, CodexAuthError, CredentialError, ModelResolutionError
from ovid_core.routing import ModelProviderOption, SelectionOption


async def test_rejected_providers_are_left_out_in_definition_order(mocker: MockerFixture) -> None:
    async def reject_last() -> ModelProviderOption:
        await asyncio.sleep(0.01)
        raise CodexAuthError('Codex token refresh failed')

    definitions = (
        build_definition(mocker, 'codex', reject_last),
        build_definition(mocker, 'openai', mocker.AsyncMock(return_value=build_option('openai'))),
        build_definition(mocker, 'custom', mocker.AsyncMock(side_effect=CredentialError('The key is missing'))),
        build_definition(mocker, 'cerebras', mocker.AsyncMock(return_value=build_option('cerebras'))),
    )

    options = await ProviderRegistry(definitions).get_model_options()

    assert [provider.value for provider in options.providers] == ['openai', 'cerebras']
    assert options.rejected == ('codex', 'custom')


async def test_first_rejection_is_raised_when_every_provider_rejects(mocker: MockerFixture) -> None:
    first = CodexAuthError('Codex token refresh failed')
    definitions = (
        build_definition(mocker, 'codex', mocker.AsyncMock(side_effect=first)),
        build_definition(mocker, 'claude', mocker.AsyncMock(side_effect=ClaudeAuthError('The login ended'))),
    )

    with pytest.raises(CodexAuthError) as raised:
        await ProviderRegistry(definitions).get_model_options()

    assert raised.value is first


@pytest.mark.parametrize('returns_other_provider', [False, True])
async def test_other_errors_fail_the_call_and_leave_no_background_load(
    mocker: MockerFixture, returns_other_provider: bool
) -> None:
    ended = asyncio.Event()

    async def load_slowly() -> ModelProviderOption:
        try:
            await asyncio.sleep(0.01)
            return build_option('openai')
        finally:
            ended.set()

    broken = (
        mocker.AsyncMock(return_value=build_option('other'))
        if returns_other_provider
        else mocker.AsyncMock(side_effect=ModelResolutionError('Codex model catalog request failed'))
    )
    definitions = (
        build_definition(mocker, 'claude', mocker.AsyncMock(side_effect=ClaudeAuthError('The login ended'))),
        build_definition(mocker, 'codex', broken),
        build_definition(mocker, 'openai', load_slowly),
    )

    with pytest.raises(ModelResolutionError):
        await ProviderRegistry(definitions).get_model_options()

    assert ended.is_set()


def build_definition(mocker: MockerFixture, provider: str, load_models: ProviderModelLoader) -> ProviderDefinition:
    return ProviderDefinition(
        id=provider,
        label=provider,
        flows=(mocker.Mock(id='api-key'),),
        credentials=mocker.Mock(is_connected=mocker.AsyncMock(return_value=True)),
        load_models=load_models,
    )


def build_option(provider: str) -> ModelProviderOption:
    return ModelProviderOption(value=provider, label=provider, models=(SelectionOption(value='model', label='model'),))
