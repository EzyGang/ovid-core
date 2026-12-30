import inspect
from typing import Any

import pytest
from pydantic_ai.providers import Provider, infer_provider_class
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import (
    get_available_api_key_model_options,
    get_available_model_options,
    get_known_models,
)
from ovid_core.adapters.pydantic_ai.models import get_api_key_provider_options, get_available_api_key_providers
from ovid_core.errors import ProviderPackageError
from ovid_core.routing import KnownModel


def test_known_models_split_provider_identifiers(mocker: MockerFixture) -> None:
    mocker.patch(
        'ovid_core.adapters.pydantic_ai.models.known_model_names',
        return_value=('openai:gpt-5.6-sol', 'anthropic:claude-sonnet-5', 'test'),
    )

    assert get_known_models() == (
        KnownModel(provider='openai', model='gpt-5.6-sol'),
        KnownModel(provider='anthropic', model='claude-sonnet-5'),
        KnownModel(provider='test', model='test'),
    )


def test_available_options_are_grouped_sorted_and_versioned(mocker: MockerFixture) -> None:
    mocker.patch(
        'ovid_core.adapters.pydantic_ai.models.known_model_names',
        return_value=('openai:gpt-z', 'openai:gpt-a', 'test'),
    )

    options = get_available_model_options(
        additional_models=(
            KnownModel(provider='codex-subscription', model='gpt-codex'),
            KnownModel(provider='openai', model='gpt-a'),
        )
    )

    assert options.schema_version == 1
    assert tuple(provider.value for provider in options.providers) == ('codex-subscription', 'openai')
    assert tuple(model.value for model in options.providers[1].models) == ('gpt-a', 'gpt-z')
    assert tuple(option.value for option in options.reasoning_efforts) == (
        'off',
        'minimal',
        'low',
        'medium',
        'high',
        'xhigh',
    )
    assert options.model_dump(mode='json')['providers'][0]['models'][0]['value'] == 'gpt-codex'


def test_api_key_options_exclude_unavailable_and_keyless_providers(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    models = (
        KnownModel(provider='openai', model='gpt-a'),
        KnownModel(provider='missing-sdk', model='model'),
        KnownModel(provider='keyless', model='model'),
        KnownModel(provider='test', model='test'),
    )
    keyless = mocker.Mock(__signature__=inspect.Signature())

    def resolve_provider(provider: str) -> type[Provider[Any]]:
        if provider == 'missing-sdk':
            raise ImportError('Optional provider SDK is unavailable') from ModuleNotFoundError('missing_sdk')
        if provider == 'keyless':
            return keyless
        return infer_provider_class(provider)

    mocker.patch('ovid_core.adapters.pydantic_ai.models.get_known_models', return_value=models)
    mocker.patch('ovid_core.adapters.pydantic_ai.models.infer_provider_class', side_effect=resolve_provider)

    options = get_available_api_key_model_options()

    assert tuple(provider.value for provider in options.providers) == ('openai',)
    assert tuple(model.value for model in options.providers[0].models) == ('gpt-a',)
    assert get_available_api_key_providers() == ('openai',)
    assert caplog.messages == []


def _build_import_error() -> ImportError:
    error = ImportError('secret-value')
    error.__cause__ = ModuleNotFoundError('dependency')
    return error


@pytest.mark.parametrize(
    'error',
    (
        AttributeError('secret-value'),
        OSError('secret-value'),
        ImportError('secret-value'),
        # `cohere` is installed, but a package that it needs is not.
        _build_import_error(),
    ),
)
def test_a_provider_package_that_does_not_load_hides_only_its_provider(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    models = tuple(KnownModel(provider=provider, model='gpt-a') for provider in ('cohere', 'openai'))

    def resolve_provider(provider: str) -> type[Provider[Any]]:
        if provider == 'cohere':
            raise error
        return infer_provider_class(provider)

    mocker.patch('ovid_core.adapters.pydantic_ai.models.get_known_models', return_value=models)
    mocker.patch('ovid_core.adapters.pydantic_ai.models.infer_provider_class', side_effect=resolve_provider)

    options = get_available_api_key_model_options()

    assert tuple(provider.value for provider in options.providers) == ('openai',)
    assert [record.levelname for record in caplog.records] == ['WARNING']
    assert "'cohere'" in caplog.text and type(error).__name__ in caplog.text
    assert 'secret-value' not in caplog.text
    with pytest.raises(ProviderPackageError, match='cohere'):
        get_api_key_provider_options('cohere')


def test_the_provider_list_agrees_with_the_loaded_provider_classes() -> None:
    """The list trusts a table of SDKs, so an upgrade of Pydantic AI can make it wrong."""
    options = get_available_api_key_model_options()

    assert get_available_api_key_providers() == tuple(provider.value for provider in options.providers)
    assert tuple(get_api_key_provider_options(provider.value) for provider in options.providers) == options.providers


def test_the_provider_list_leaves_out_providers_without_their_sdk(mocker: MockerFixture) -> None:
    models = tuple(KnownModel(provider=provider, model='model') for provider in ('cohere', 'google', 'openai'))
    mocker.patch('ovid_core.adapters.pydantic_ai.models.get_known_models', return_value=models)
    mocker.patch('ovid_core.adapters.pydantic_ai.models._SLOW_PROVIDER_SDKS', {'cohere': 'no_sdk', 'google': 'no.sdk'})

    assert get_available_api_key_providers() == ('openai',)
