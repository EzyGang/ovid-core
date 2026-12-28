import pytest
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pytest_mock import MockerFixture

from ovid_core import AgentFactory, DefaultModelFactory
from ovid_core.agents import AgentDefinition
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.routing import ModelRef, NativeCompactionSupport, PromptCacheSupport


async def _get_test_key(model_id: str, provider: str) -> SecretStr:
    del model_id, provider
    return SecretStr('test-key')


@pytest.mark.parametrize(
    ('provider', 'model', 'search', 'fetch'),
    (
        ('anthropic', 'claude-sonnet-4-5', True, True),
        ('openai-responses', 'gpt-5.4', True, False),
        ('bedrock', 'us.anthropic.claude-sonnet-4-5-20250929-v1:0', False, False),
    ),
)
async def test_prepared_context_reports_the_provider_run_web_tools_of_the_model(
    provider: str, model: str, search: bool, fetch: bool, mocker: MockerFixture
) -> None:
    mocker.patch.dict('os.environ', {'AWS_DEFAULT_REGION': 'us-east-1'})
    config = OvidConfig.model_validate({'models': {'primary': {'provider': provider, 'model': model}}})
    factory = AgentFactory(config=config, model_factory=DefaultModelFactory(provider_api_key=_get_test_key))
    definition = AgentDefinition[None, str](model=ModelRef(name='primary'), deps_type=type(None), output_type=str)

    context = (await factory.prepare(definition)).context

    assert (context.native_web_search, context.native_web_fetch, context.image_input) == (search, fetch, True)


@pytest.mark.parametrize(
    ('provider', 'model', 'settings', 'prompt_cache', 'compaction'),
    (
        ('anthropic', 'claude-sonnet-4-5', {}, 'anthropic', 'anthropic'),
        ('gateway/anthropic', 'claude-sonnet-4-5', {}, 'anthropic', 'anthropic'),
        ('openai', 'gpt-5.4', {}, 'openai', 'openai'),
        ('openai', 'gpt-5.4', {'openai_store': False}, 'openai', 'openai_stateless'),
        ('gateway/openai', 'gpt-5.4', {}, 'openai', 'openai'),
        ('meta', 'muse', {}, None, None),
        ('openai-chat', 'gpt-5.4', {}, None, None),
        ('bedrock', 'us.anthropic.claude-sonnet-4-5-20250929-v1:0', {}, 'bedrock', None),
        ('bedrock', 'amazon.nova-pro-v1:0', {}, None, None),
        ('openrouter', 'anthropic/claude-sonnet-4.5', {}, 'openrouter', None),
        ('openrouter', 'google/gemini-3-pro', {}, None, None),
    ),
)
async def test_model_class_tells_its_prompt_cache_and_compaction_settings(
    provider: str,
    model: str,
    settings: dict[str, bool],
    prompt_cache: PromptCacheSupport | None,
    compaction: NativeCompactionSupport | None,
    mocker: MockerFixture,
) -> None:
    mocker.patch.dict(
        'os.environ',
        {'AWS_DEFAULT_REGION': 'us-east-1', 'PYDANTIC_AI_GATEWAY_BASE_URL': 'https://gateway.example.test'},
    )
    # The wrapper of a concurrency limit must not hide the class of the model.
    config = ModelConfig(provider=provider, model=model, settings=dict(settings), concurrency_limit=1)

    handle = await DefaultModelFactory(provider_api_key=_get_test_key).build(model_id='primary', config=config)

    assert (handle.capabilities.prompt_cache, handle.capabilities.native_compaction) == (prompt_cache, compaction)


async def test_a_concurrency_limit_does_not_claim_that_the_model_counts_tokens() -> None:
    config = ModelConfig(provider='test', model='test', concurrency_limit=1)

    handle = await DefaultModelFactory().build(model_id='primary', config=config)

    assert not handle.capabilities.input_token_counting


@pytest.mark.parametrize(
    ('profile_value', 'override', 'expected'),
    ((False, None, False), (False, True, True), (True, False, False)),
)
async def test_model_config_image_input_overrides_the_profile(
    mocker: MockerFixture, profile_value: bool, override: bool | None, expected: bool
) -> None:
    runtime = TestModel(profile=ModelProfile(supports_image_input=profile_value))
    mocker.patch('ovid_core.adapters.pydantic_ai.models.infer_model', return_value=runtime)

    handle = await DefaultModelFactory().build(
        model_id='primary', config=ModelConfig(provider='test', model='test', image_input=override)
    )

    assert handle.capabilities.image_input is expected
