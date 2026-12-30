import asyncio

import pytest
from pytest_mock import MockerFixture

from ovid_core.authentication import ProviderDefinition, ProviderRegistry
from ovid_core.authentication.contracts import ProviderModelLoader
from ovid_core.errors import (
    ClaudeAuthError,
    CodexAuthError,
    CredentialError,
    ErrorCode,
    ModelResolutionError,
    ProviderLoginError,
    ProviderPackageError,
)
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


@pytest.mark.parametrize(
    ('labels', 'message'),
    [
        (('Codex',), 'Codex rejected the saved login'),
        (('Codex', 'Claude'), 'Codex and Claude rejected the saved login'),
        (('Codex', 'Claude', 'Custom'), 'Codex, Claude and Custom rejected the saved login'),
    ],
)
async def test_error_names_the_providers_when_every_provider_rejects(
    mocker: MockerFixture, labels: tuple[str, ...], message: str
) -> None:
    errors = [CredentialError(f'{label} login ended') for label in labels]
    definitions = tuple(
        build_definition(mocker, label, mocker.AsyncMock(side_effect=error))
        for label, error in zip(labels, errors, strict=True)
    )

    with pytest.raises(ProviderLoginError) as raised:
        await ProviderRegistry(definitions).get_model_options()

    assert str(raised.value) == message
    assert raised.value.__cause__ is errors[0]


@pytest.mark.parametrize('error', [CodexAuthError('Refresh failed'), ModelResolutionError('Catalog failed')])
async def test_unreachable_provider_stops_the_list_beside_a_working_and_a_rejected_one(
    mocker: MockerFixture, error: CodexAuthError | ModelResolutionError
) -> None:
    error.code = ErrorCode.PROVIDER_UNAVAILABLE
    definitions = (
        build_definition(mocker, 'openai', mocker.AsyncMock(return_value=build_option('openai'))),
        build_definition(mocker, 'claude', mocker.AsyncMock(side_effect=ClaudeAuthError('The login ended'))),
        build_definition(mocker, 'Codex subscription', mocker.AsyncMock(side_effect=error)),
    )

    with pytest.raises(ProviderLoginError) as raised:
        await ProviderRegistry(definitions).get_model_options()

    assert str(raised.value) == 'Codex subscription cannot be reached. Check the network connection and try again.'
    assert raised.value.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert raised.value.__cause__ is error


async def test_a_provider_package_that_does_not_load_hides_only_its_provider(mocker: MockerFixture) -> None:
    broken = build_definition(mocker, 'groq', mocker.AsyncMock(side_effect=ProviderPackageError('groq')))
    working = build_definition(mocker, 'openai', mocker.AsyncMock(return_value=build_option('openai')))
    refused = build_definition(mocker, 'codex', mocker.AsyncMock(side_effect=CodexAuthError('The login ended')))

    options = await ProviderRegistry((broken, working)).get_model_options()

    assert [provider.value for provider in options.providers] == ['openai']
    assert options.rejected == ()
    with pytest.raises(ProviderPackageError, match='groq'):
        await ProviderRegistry((broken,)).get_model_options()
    with pytest.raises(ProviderLoginError, match='^codex rejected the saved login$'):
        await ProviderRegistry((broken, refused)).get_model_options()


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
