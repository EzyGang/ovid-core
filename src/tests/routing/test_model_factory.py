import os
from typing import cast

import pytest
from pydantic import SecretStr
from pydantic_ai import Agent
from pydantic_ai.models import Model, infer_model
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pytest_mock import MockerFixture

from ovid_core import DefaultModelFactory, ModelResolutionError
from ovid_core.adapters.pydantic_ai import get_known_models
from ovid_core.adapters.pydantic_ai._anthropic_fallback import FallbackBoundaryAnthropicModel
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.errors import CredentialError
from ovid_core.routing import ModelRef, ModelRouter


@pytest.mark.asyncio
async def test_generic_pydantic_factory_applies_settings_concurrency_and_capabilities() -> None:
    config = OvidConfig.model_validate(
        {
            'models': {
                'configured': {
                    'provider': 'test',
                    'model': 'test',
                    'settings': {'temperature': 0.2},
                    'concurrency_limit': 2,
                }
            }
        },
    )
    factory = DefaultModelFactory()
    router = ModelRouter(config=config, factory=factory)

    resolved = await router.resolve(ModelRef(name='configured'))
    upstream = await Agent(cast(Model, resolved.handle._runtime)).run('hello')
    plain = await factory.build(model_id='plain', config=ModelConfig(provider='test', model='test'))

    assert isinstance(resolved.handle._runtime, ConcurrencyLimitedModel)
    assert resolved.handle._runtime.wrapped.settings == {'temperature': 0.2}
    assert resolved.handle.capabilities.tools
    assert upstream.output == 'success (no tool calls)'
    assert isinstance(plain._runtime, TestModel)


@pytest.mark.asyncio
async def test_default_factory_discovers_context_window_from_model_metadata(mocker: MockerFixture) -> None:
    model = OpenAIResponsesModel('gpt-5.4', provider=OpenAIProvider(api_key='test-key'))
    mocker.patch('ovid_core.adapters.pydantic_ai.models.infer_model', return_value=model)

    async with model:
        handle = await DefaultModelFactory().build(
            model_id='primary',
            config=ModelConfig(provider='openai', model='gpt-5.4'),
        )

    assert handle.context_window == 1_050_000


@pytest.mark.asyncio
async def test_anthropic_route_keeps_the_inferred_provider_settings_and_profile() -> None:
    async def resolve_provider_api_key(_model_id: str, _provider: str) -> SecretStr:
        return SecretStr('anthropic-key')

    handle = await DefaultModelFactory(provider_api_key=resolve_provider_api_key).build(
        model_id='primary',
        config=ModelConfig(provider='anthropic', model='claude-sonnet-4-5', settings={'max_tokens': 512}),
    )
    model = handle._runtime
    assert isinstance(model, FallbackBoundaryAnthropicModel)
    inferred = infer_model('anthropic:claude-sonnet-4-5', provider_factory=lambda _name: model.provider)

    async with model:
        assert isinstance(model.provider, AnthropicProvider)
        assert model.client.api_key == 'anthropic-key'
        assert model.settings == {'max_tokens': 512}
        assert model.profile == inferred.profile


@pytest.mark.asyncio
async def test_context_discovery_falls_back_from_custom_url_to_provider(mocker: MockerFixture) -> None:
    provider = OpenAIProvider(base_url='https://models.example.test/v1', api_key='test-key')
    model = OpenAIResponsesModel('gpt-5.4', provider=provider)
    mocker.patch('ovid_core.adapters.pydantic_ai.models.infer_model', return_value=model)

    async with model:
        handle = await DefaultModelFactory().build(
            model_id='primary',
            config=ModelConfig(provider='openai', model='gpt-5.4'),
        )

    assert handle.context_window == 1_050_000


@pytest.mark.asyncio
async def test_application_gateway_key_preserves_gateway_endpoint(mocker: MockerFixture) -> None:
    mocker.patch.dict('os.environ', {'PYDANTIC_AI_GATEWAY_BASE_URL': 'https://gateway.example.test/proxy'})

    async def resolve_provider_api_key(model_id: str, provider: str) -> SecretStr:
        return SecretStr('synthetic-gateway-key')

    handle = await DefaultModelFactory(provider_api_key=resolve_provider_api_key).build(
        model_id='gateway',
        config=ModelConfig(provider='gateway/openai', model='gpt-4o'),
    )
    model = cast(Model, handle._runtime)
    async with model:
        assert str(model.base_url) == 'https://gateway.example.test/proxy/openai/'


async def test_resolver_none_preserves_provider_defaults(mocker: MockerFixture) -> None:
    mocker.patch.dict('os.environ', {'OPENAI_API_KEY': 'environment-key'})
    resolver = mocker.AsyncMock(return_value=None)
    handle = await DefaultModelFactory(provider_api_key=resolver).build(
        model_id='primary',
        config=ModelConfig(provider='openai-chat', model='gpt-4o'),
    )
    model = cast(Model, handle._runtime)
    async with model:
        assert isinstance(model.provider, OpenAIProvider)
        assert model.provider.client.api_key == 'environment-key'

    handle = await DefaultModelFactory(provider_api_key=resolver).build(
        model_id='test',
        config=ModelConfig(provider='test', model='test'),
    )
    assert (await Agent(cast(Model, handle._runtime)).run('hello')).output == 'success (no tool calls)'


async def test_model_construction_preserves_application_credential_failure() -> None:
    async def raise_unavailable(_model_id: str, _provider: str) -> SecretStr:
        raise CredentialError('Provider credentials are unavailable')

    with pytest.raises(CredentialError):
        await DefaultModelFactory(provider_api_key=raise_unavailable).build(
            model_id='primary', config=ModelConfig(provider='openai', model='gpt-4o')
        )


async def test_a_missing_provider_environment_variable_is_a_credential_failure(mocker: MockerFixture) -> None:
    mocker.patch.dict(os.environ, {}, clear=True)

    async def read_environment_key(_model_id: str, _provider: str) -> SecretStr | None:
        return None

    with pytest.raises(CredentialError, match='GROQ_API_KEY') as captured:
        await DefaultModelFactory(provider_api_key=read_environment_key).build(
            model_id='primary', config=ModelConfig(provider='groq', model='llama-3.3-70b-versatile')
        )
    assert captured.value.__cause__ is None
    mocker.patch.dict(os.environ, {'GROQ_API_KEY': 'environment-secret'})
    handle = await DefaultModelFactory(provider_api_key=read_environment_key).build(
        model_id='primary', config=ModelConfig(provider='groq', model='llama-3.3-70b-versatile')
    )
    assert handle.model_name == 'llama-3.3-70b-versatile'


@pytest.mark.asyncio
async def test_known_catalog_and_generic_construction_errors_are_safe() -> None:
    catalog = get_known_models()
    factory = DefaultModelFactory()

    assert catalog
    assert all(model.provider and model.model for model in catalog)
    assert any(model.provider == 'openai' for model in catalog)
    with pytest.raises(ModelResolutionError) as captured:
        await factory.build(
            model_id='broken',
            config=ModelConfig(provider='unknown', model='model', settings={'api_key': 'secret-value'}),
        )

    assert 'secret-value' not in repr(captured.value)
    assert captured.value.__cause__ is None


@pytest.mark.parametrize(
    ('provider', 'model', 'reason'),
    (
        ('nope', 'model', "the provider 'nope' is unknown"),
        ('voyageai', 'model', 'Please install the `voyageai` package'),
        ('elevenlabs', 'model', 'Unknown model: elevenlabs:model'),
        ('snowflake', 'model', 'TypeError'),
    ),
)
async def test_a_model_that_cannot_be_built_names_the_reason(provider: str, model: str, reason: str) -> None:
    async def get_key(_model_id: str, _provider: str) -> SecretStr:
        return SecretStr('key-secret')

    with pytest.raises(ModelResolutionError) as captured:
        await DefaultModelFactory(provider_api_key=get_key).build(
            model_id='primary', config=ModelConfig(provider=provider, model=model)
        )

    assert str(captured.value).startswith(f"model 'primary' construction failed: {reason}")


async def test_the_text_of_an_unexpected_construction_error_stays_private(mocker: MockerFixture) -> None:
    mocker.patch('ovid_core.adapters.pydantic_ai.models.infer_model', side_effect=ValueError('key-secret'))

    with pytest.raises(ModelResolutionError) as captured:
        await DefaultModelFactory().build(model_id='primary', config=ModelConfig(provider='openai', model='gpt-4o'))

    assert str(captured.value) == "model 'primary' construction failed: ValueError"
