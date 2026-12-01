import sys
from typing import Any

import pytest
from pydantic import ValidationError
from pydantic_ai.capabilities import AbstractCapability, WebFetch, WebSearch
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pytest_mock import MockerFixture

import tests.support.integration_consumer as consumer
from ovid_core import AgentConstructionError
from ovid_core.adapters.pydantic_ai import adapt_integration_capability
from ovid_core.capabilities import ProviderCapability, WebFetchCapabilityConfig, WebSearchCapabilityConfig
from ovid_core.messages import ToolReturnPart
from tests.support.agent_helpers import agent_factory


type WebConfig = WebSearchCapabilityConfig | WebFetchCapabilityConfig

_NO_NATIVE_TOOLS = ModelProfile(supported_native_tools=frozenset())


@pytest.mark.parametrize(
    ('config', 'expected'),
    [
        (WebSearchCapabilityConfig(), WebSearch[None](native=True)),
        (WebFetchCapabilityConfig(), WebFetch[None](native=True)),
    ],
)
def test_default_web_configs_build_the_native_only_upstream_capability(
    config: WebConfig,
    expected: AbstractCapability[None],
) -> None:
    assert adapt_integration_capability(ProviderCapability[None](id=config.kind, config=config)) == expected


@pytest.mark.parametrize(
    ('config', 'profile', 'function_tools', 'native_tools'),
    [
        (WebFetchCapabilityConfig(strategy='local'), None, {'web_fetch'}, set()),
        (WebFetchCapabilityConfig(strategy='auto'), _NO_NATIVE_TOOLS, {'web_fetch'}, set()),
        (WebFetchCapabilityConfig(strategy='auto'), None, set(), {'web_fetch'}),
        (WebSearchCapabilityConfig(strategy='local'), None, {'duckduckgo_search'}, set()),
        (WebSearchCapabilityConfig(strategy='auto'), _NO_NATIVE_TOOLS, {'duckduckgo_search'}, set()),
        (WebSearchCapabilityConfig(strategy='auto'), None, set(), {'web_search'}),
    ],
)
async def test_web_strategies_select_the_tools_that_the_model_sees(
    config: WebConfig,
    profile: ModelProfile | None,
    function_tools: set[str],
    native_tools: set[str],
) -> None:
    seen: list[tuple[set[str], set[str]]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        native = {tool.kind for tool in info.model_request_parameters.native_tools}
        seen.append(({tool.name for tool in info.function_tools}, native))
        return ModelResponse(parts=(TextPart('done'),))

    capability = ProviderCapability[None](id=config.kind, config=config)
    agent = await agent_factory({'primary': FunctionModel(respond, profile=profile)}).build(
        consumer.integration_definition((capability,))
    )
    await agent.run('Use the web.', deps=None)

    assert seen == [(function_tools, native_tools)]


async def test_local_web_fetch_refuses_private_addresses_without_failing_the_run() -> None:
    calls = (
        ToolCallPart('web_fetch', {'url': 'http://127.0.0.1/'}, 'loopback'),
        ToolCallPart('web_fetch', {'url': 'http://169.254.169.254/'}, 'metadata'),
    )
    responses = iter((ModelResponse(parts=calls), ModelResponse(parts=(TextPart('refused'),))))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return next(responses)

    capability = ProviderCapability[None](id='web_fetch', config=WebFetchCapabilityConfig(strategy='local'))
    agent = await agent_factory({'primary': FunctionModel(respond)}).build(
        consumer.integration_definition((capability,))
    )
    result = await agent.run('Fetch the private addresses.', deps=None)

    returns = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert result.output == 'refused'
    assert sorted((part.tool_call_id, part.outcome, 'is blocked' in str(part.content)) for part in returns) == [
        ('loopback', 'retried', True),
        ('metadata', 'retried', True),
    ]


@pytest.mark.parametrize(
    ('config_type', 'values', 'message'),
    [
        (WebFetchCapabilityConfig, {'strategy': 'local', 'max_uses': 1}, 'max_uses requires the native'),
        (WebFetchCapabilityConfig, {'strategy': 'auto', 'max_uses': 1}, 'max_uses requires the native'),
        (WebFetchCapabilityConfig, {'strategy': 'local', 'enable_citations': True}, 'local web fetch cannot'),
        (WebFetchCapabilityConfig, {'strategy': 'local', 'max_content_tokens': 1}, 'local web fetch cannot'),
        (WebSearchCapabilityConfig, {'strategy': 'local', 'allowed_domains': ['a.example']}, 'require the native'),
        (WebSearchCapabilityConfig, {'strategy': 'auto', 'blocked_domains': ['a.example']}, 'require the native'),
        (WebSearchCapabilityConfig, {'strategy': 'auto', 'max_uses': 1}, 'require the native'),
        (WebSearchCapabilityConfig, {'strategy': 'local', 'external_web_access': False}, 'require the native'),
        (WebSearchCapabilityConfig, {'strategy': 'local', 'search_context_size': 'low'}, 'local web search cannot'),
    ],
)
def test_web_configs_reject_native_only_fields_for_local_strategies(
    config_type: type[WebConfig],
    values: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        config_type.model_validate(values)


@pytest.mark.parametrize(
    ('config', 'missing', 'cached', 'message'),
    [
        (
            WebFetchCapabilityConfig(strategy='local'),
            ('markdownify',),
            'pydantic_ai.common_tools.web_fetch',
            r'ovid-core\[web-fetch\]',
        ),
        (
            WebSearchCapabilityConfig(strategy='local'),
            ('ddgs', 'ddgs.ddgs'),
            'pydantic_ai.common_tools.duckduckgo',
            r'ovid-core\[web-search\]',
        ),
    ],
)
def test_local_web_tools_report_the_missing_ovid_extra(
    mocker: MockerFixture,
    config: WebConfig,
    missing: tuple[str, ...],
    cached: str,
    message: str,
) -> None:
    mocker.patch.dict(sys.modules, dict.fromkeys(missing))
    sys.modules.pop(cached, None)

    with pytest.raises(AgentConstructionError, match=message):
        adapt_integration_capability(ProviderCapability[None](id=config.kind, config=config))
