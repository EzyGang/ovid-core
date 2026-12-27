from collections.abc import Iterator
from typing import cast

import pytest
from genai_prices.data_snapshot import DataSnapshot, set_custom_snapshot
from genai_prices.types import ClauseEquals, ModelInfo
from genai_prices.types import Provider as PriceProvider
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import (
    CodexSubscriptionModelFactory,
    get_available_api_key_model_options,
    get_available_api_key_models,
    get_known_models,
)
from ovid_core.authentication import create_default_provider_registry
from ovid_core.codex import CodexAuth, MemoryCodexTokenStore
from ovid_core.routing import KnownModel


@pytest.fixture(autouse=True)
def restore_snapshot() -> Iterator[None]:
    yield
    set_custom_snapshot(None)


def test_higher_versions_of_known_lines_join_the_list_once_in_version_order(mocker: MockerFixture) -> None:
    mocker.patch(
        'ovid_core.adapters.pydantic_ai.models.known_model_names',
        return_value=(
            'anthropic:claude-opus-4-8',
            'anthropic:claude-opus-5-5',
            'google:gemini-3.1-pro-preview',
            'openai:gpt-6.9-sol',
            'openai:gpt-oss-120b',
            'heroku:claude-opus-5-5',
        ),
    )
    install_prices(
        anthropic=('claude-opus-5-6', 'claude-opus-5-5', 'claude-opus-5', 'claude-opus-5-6-20270101'),
        google=('gemini-4-pro', 'gemini-4-pro-image', 'gemini-embedding-9'),
        openai=('gpt-6.10-sol', 'gpt-6.10-sol-law', 'gpt-7o-sol', 'gpt-image-9', 'gpt-oss-120b', 'tts-9'),
    )

    options = get_available_api_key_model_options()

    assert {provider.value: [model.value for model in provider.models] for provider in options.providers} == {
        'anthropic': ['claude-opus-4-8', 'claude-opus-5-5', 'claude-opus-5-6'],
        'google': ['gemini-3.1-pro-preview', 'gemini-4-pro'],
        'heroku': ['claude-opus-5-5'],
        'openai': ['gpt-6.9-sol', 'gpt-6.10-sol', 'gpt-oss-120b'],
    }
    assert all(provider.accepts_unlisted for provider in options.providers)


def test_installed_packages_list_the_current_model_without_a_price_update() -> None:
    models = get_available_api_key_models()

    assert models.count(KnownModel(provider='anthropic', model='claude-opus-5-6')) == 1


def test_models_that_cannot_run_an_agent_stay_out_of_the_list() -> None:
    models = get_available_api_key_models()

    for model in (
        KnownModel(provider='google', model='gemini-3-pro-image'),
        KnownModel(provider='google', model='gemini-nano-banana-3'),
        KnownModel(provider='google-decisions', model='gemini-decision-1'),
        KnownModel(provider='openai-decisions', model='gpt-6-luna'),
    ):
        assert model in get_known_models()
        assert model not in models


async def test_registry_lists_the_models_of_a_later_price_update(mocker: MockerFixture) -> None:
    registry = create_default_provider_registry(
        api_key_store=lambda _provider: mocker.Mock(load=mocker.AsyncMock(return_value=SecretStr('key'))),
        codex_auth=cast(CodexAuth, mocker.Mock()),
        codex_store=MemoryCodexTokenStore(),
        http_client=mocker.Mock(),
        model_factory=cast(CodexSubscriptionModelFactory, mocker.Mock()),
    )
    install_prices(anthropic=('claude-opus-99',))

    options = await registry.get_provider('anthropic').fetch_models()

    assert 'claude-opus-99' in {model.value for model in options.models}


def install_prices(**models: tuple[str, ...]) -> None:
    providers = [
        PriceProvider(
            id=provider,
            name=provider,
            api_pattern=provider,
            models=[ModelInfo(id=name, match=ClauseEquals(equals=name)) for name in names],
        )
        for provider, names in models.items()
    ]
    set_custom_snapshot(DataSnapshot(providers=providers, from_auto_update=True))
