from typing import cast

import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import CodexSubscriptionModelFactory
from ovid_core.authentication import (
    APIKeyAuthenticationFlow,
    ProviderDefinition,
    StoredAPIKeyBinding,
    create_default_provider_registry,
)
from ovid_core.codex import CodexAuth, MemoryCodexTokenStore
from tests.support.credentials import MemoryStore, build_provider_loader, build_provider_option


def test_default_registry_derives_pydantic_providers_and_applies_overrides(
    mocker: MockerFixture,
) -> None:
    mocker.patch(
        'ovid_core.adapters.pydantic_ai.models.known_model_names',
        return_value=('openai:gpt', 'cerebras:model'),
    )
    stores: list[str] = []

    def create_api_key_store(provider: str) -> MemoryStore[SecretStr]:
        stores.append(provider)
        return MemoryStore()

    codex_auth = cast(CodexAuth, mocker.Mock())
    codex_store = MemoryCodexTokenStore()
    http_client = mocker.Mock()
    model_factory = cast(CodexSubscriptionModelFactory, mocker.Mock())
    registry = create_default_provider_registry(
        api_key_store=create_api_key_store,
        codex_auth=codex_auth,
        codex_store=codex_store,
        http_client=http_client,
        model_factory=model_factory,
        excluded_provider_ids={'cerebras'},
    )
    assert [definition.id for definition in registry.definitions] == ['codex-subscription', 'openai']
    assert stores == ['openai']
    without_codex = create_default_provider_registry(
        api_key_store=create_api_key_store,
        codex_auth=codex_auth,
        codex_store=codex_store,
        http_client=http_client,
        model_factory=model_factory,
        excluded_provider_ids={'codex-subscription', 'cerebras'},
    )
    assert [definition.id for definition in without_codex.definitions] == ['openai']

    custom_binding = StoredAPIKeyBinding(MemoryStore[SecretStr]())
    custom = ProviderDefinition(
        id='openai',
        label='Custom OpenAI',
        flows=(APIKeyAuthenticationFlow(binding=custom_binding),),
        credentials=custom_binding,
        load_models=build_provider_loader(build_provider_option('openai')),
    )
    overridden = create_default_provider_registry(
        api_key_store=create_api_key_store,
        codex_auth=codex_auth,
        codex_store=codex_store,
        http_client=http_client,
        model_factory=model_factory,
        custom_definitions=(custom,),
    )
    assert overridden.get_provider('openai') is custom
    with pytest.raises(ValueError, match='custom provider definition ids'):
        create_default_provider_registry(
            api_key_store=create_api_key_store,
            codex_auth=codex_auth,
            codex_store=codex_store,
            http_client=http_client,
            model_factory=model_factory,
            custom_definitions=(custom, custom),
        )
