import sys

import pytest
from pydantic import ValidationError
from pydantic_ai.capabilities import ImageGeneration, Thinking, ToolSearch, WebFetch, WebSearch, XSearch
from pydantic_ai.messages import BinaryContent, ModelRequest, UserPromptPart
from pydantic_ai.models.anthropic import AnthropicCompaction
from pydantic_ai.models.openai import OpenAICompaction
from pytest_mock import MockerFixture

import tests.support.integration_consumer as consumer
from ovid_core import AgentConstructionError
from ovid_core.adapters.pydantic_ai import adapt_integration_capability
from ovid_core.capabilities import OpenAICompactionCapabilityConfig, ProviderCapability


def test_provider_capabilities_adapt_explicitly_to_upstream_native_behavior() -> None:
    sources = consumer.build_provider_capabilities()
    adapted = tuple(adapt_integration_capability(source) for source in sources)

    assert tuple(type(capability) for capability in adapted) == (
        Thinking,
        WebSearch,
        WebFetch,
        ImageGeneration,
        XSearch,
        ToolSearch,
        OpenAICompaction,
        AnthropicCompaction,
    )
    assert adapted[0].effort == 'high'
    assert adapted[1].native.kind == 'web_search'
    assert adapted[1].local is None
    assert adapted[2].native.kind == 'web_fetch'
    assert adapted[2].local is None
    assert adapted[3].native.kind == 'image_generation'
    assert adapted[3].local is None
    assert adapted[4].native.kind == 'x_search'
    assert adapted[4].local is None
    assert adapted[5].strategy == 'keywords'
    assert adapted[5].max_results == 4
    assert adapted[6].token_threshold == 100_000
    assert adapted[7].token_threshold == 100_000


def test_provider_capability_identity_and_configuration_validation_are_stable() -> None:
    source = ProviderCapability[None](
        id='reasoning',
        description='Load reasoning only when needed.',
        defer_loading=True,
        config=consumer.build_provider_capabilities()[0].config,
    )
    adapted = adapt_integration_capability(source)

    assert adapted.id == 'reasoning'
    assert adapted.description == 'Load reasoning only when needed.'
    assert adapted.defer_loading is True

    for values in (
        {'stateless': True, 'token_threshold': 1},
        {'stateless': False, 'message_count_threshold': 1},
        {'stateless': False, 'estimated_token_threshold': 1},
        {'stateless': True, 'message_count_threshold': 1, 'estimated_token_threshold': 1},
        {'stateless': True},
    ):
        with pytest.raises(ValidationError):
            OpenAICompactionCapabilityConfig.model_validate(values)

    estimated = ProviderCapability[None](
        id='estimated-compaction',
        config=OpenAICompactionCapabilityConfig(stateless=True, estimated_token_threshold=1_000),
    )
    native = adapt_integration_capability(estimated)
    assert isinstance(native, OpenAICompaction)
    assert native.trigger is not None
    assert native.trigger([ModelRequest(parts=(UserPromptPart('x' * 10_000),))])
    assert not native.trigger([ModelRequest(parts=(UserPromptPart('x'),))])


@pytest.mark.parametrize(('images', 'compacts'), ((1, False), (7, True)))
def test_an_image_counts_with_its_fixed_cost_for_the_compaction_trigger(images: int, compacts: bool) -> None:
    native = adapt_integration_capability(
        ProviderCapability[None](
            id='compaction', config=OpenAICompactionCapabilityConfig(stateless=True, estimated_token_threshold=10_000)
        )
    )
    image = BinaryContent(data=bytes(1_048_576), media_type='image/png')

    assert native.trigger([ModelRequest(parts=(UserPromptPart(['Look.', *[image] * images]),))]) is compacts


@pytest.mark.parametrize(
    ('module_name', 'source_index', 'message'),
    [
        ('pydantic_ai.models.openai', 6, 'OpenAI provider integration'),
        ('pydantic_ai.models.anthropic', 7, 'Anthropic provider integration'),
    ],
)
def test_provider_compaction_reports_missing_provider_extra(
    mocker: MockerFixture,
    module_name: str,
    source_index: int,
    message: str,
) -> None:
    mocker.patch.dict(sys.modules, {module_name: None})

    with pytest.raises(AgentConstructionError, match=message):
        adapt_integration_capability(consumer.build_provider_capabilities()[source_index])
