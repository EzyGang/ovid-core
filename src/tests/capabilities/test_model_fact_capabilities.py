import json
from typing import Any

import httpx2
import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core.agents import AgentDefinition, AgentFactory
from ovid_core.capabilities import (
    AnthropicCompactionCapabilityConfig,
    AnthropicPromptCacheCapability,
    OpenAICompactionCapabilityConfig,
    OpenAIPromptCacheKeyCapability,
    ProviderCapability,
    ProviderCapabilityConfig,
    create_native_compaction_config,
    create_prompt_cache_capability,
)
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.errors import ProviderError
from ovid_core.routing import ModelRef, NativeCompactionSupport


def test_prompt_cache_support_selects_the_capability() -> None:
    assert create_prompt_cache_capability(None) is None
    assert create_prompt_cache_capability('openai', ttl='1h') == OpenAIPromptCacheKeyCapability()
    assert create_prompt_cache_capability('bedrock', ttl='1h') == AnthropicPromptCacheCapability(
        route='bedrock', ttl='1h'
    )


@pytest.mark.parametrize(
    ('support', 'token_threshold', 'expected'),
    (
        (None, 100_000, None),
        ('openai', None, OpenAICompactionCapabilityConfig()),
        ('openai', 1_000, OpenAICompactionCapabilityConfig(token_threshold=1_000)),
        ('openai_stateless', None, None),
        ('openai_stateless', 9, OpenAICompactionCapabilityConfig(stateless=True, estimated_token_threshold=9)),
        ('anthropic', None, None),
        ('anthropic', 49_999, None),
        ('anthropic', 50_000, AnthropicCompactionCapabilityConfig(token_threshold=50_000)),
    ),
)
def test_compaction_support_selects_the_mode_and_keeps_the_limit_of_the_provider(
    support: NativeCompactionSupport | None, token_threshold: int | None, expected: ProviderCapabilityConfig | None
) -> None:
    assert create_native_compaction_config(support, token_threshold=token_threshold) == expected


async def test_a_claude_model_behind_the_gateway_sends_the_cache_marks_and_the_compaction(
    mocker: MockerFixture,
) -> None:
    requests: list[httpx2.Request] = []

    def refuse(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(400, json={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': 'no'}})

    async def get_key(model_id: str, provider: str) -> SecretStr:
        del model_id, provider
        return SecretStr('test-key')

    mocker.patch.dict('os.environ', {'PYDANTIC_AI_GATEWAY_BASE_URL': 'https://gateway.example.test'})
    mocker.patch(
        'pydantic_ai.providers.gateway.create_async_httpx2_client',
        return_value=httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)),
    )
    config = OvidConfig(models={'main': ModelConfig(provider='gateway/anthropic', model='claude-sonnet-5')})
    factory = AgentFactory(config=config, provider_api_key=get_key)
    definition = AgentDefinition[None, str](
        model=ModelRef(name='main'), deps_type=type(None), output_type=str, instructions=('Be brief.',)
    )
    prepared = await factory.prepare(definition)
    cache = create_prompt_cache_capability(prepared.context.prompt_cache)
    compaction = create_native_compaction_config(prepared.context.native_compaction, token_threshold=100_000)
    assert cache is not None and compaction is not None

    prepared = factory.extend_prepared(prepared, (cache, ProviderCapability(id='compaction', config=compaction)))
    with pytest.raises(ProviderError, match='status 400'):
        await factory.build_prepared(prepared).run('Hi.', deps=None)

    body: dict[str, Any] = json.loads(requests[0].content)
    assert requests[0].url.host == 'gateway.example.test'
    assert body['system'][-1]['cache_control']['type'] == 'ephemeral'
    assert body['context_management']['edits'][0]['trigger'] == {'type': 'input_tokens', 'value': 100_000}
