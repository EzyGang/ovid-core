import pytest
from pydantic import SecretStr
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pytest_mock import MockerFixture

from ovid_core import AgentFactory, DefaultModelFactory
from ovid_core.agents import AgentDefinition
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.routing import ModelRef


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
