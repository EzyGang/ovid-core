import json
from typing import Any, cast

from fastmcp.client.transports import StdioTransport
from pydantic_ai import RunContext
from pydantic_ai.capabilities import (
    AbstractCapability,
    Capability,
    ImageGeneration,
    Thinking,
    ToolSearch,
    WebFetch,
    WebSearch,
    XSearch,
)
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_core import to_jsonable_python

from ovid_core.adapters.pydantic_ai._deferred_tools import adapt_deferred_answer_capability
from ovid_core.adapters.pydantic_ai.budget import adapt_request_budget_capability
from ovid_core.adapters.pydantic_ai.capabilities import _pydantic_ai_capability
from ovid_core.adapters.pydantic_ai.compaction import adapt_compaction_capability
from ovid_core.adapters.pydantic_ai.history import HistoryProcessorAdapter
from ovid_core.adapters.pydantic_ai.skills import adapt_skills_capability
from ovid_core.capabilities.base import BaseCapability
from ovid_core.capabilities.budget import RequestBudgetCapability
from ovid_core.capabilities.deferred import DeferredToolAnswerCapability
from ovid_core.capabilities.history import HistoryProcessorCapability
from ovid_core.capabilities.integrations import (
    AnthropicCompactionCapabilityConfig,
    ImageGenerationCapabilityConfig,
    OpenAICompactionCapabilityConfig,
    ProviderCapability,
    ThinkingCapabilityConfig,
    ToolSearchCapabilityConfig,
    WebFetchCapabilityConfig,
    WebSearchCapabilityConfig,
    XSearchCapabilityConfig,
)
from ovid_core.compaction.capability import CompactionCapability
from ovid_core.credentials.resolvers import CredentialResolver
from ovid_core.errors import AgentConstructionError
from ovid_core.mcp.capability import MCPServerCapability, create_mcp_capability
from ovid_core.mcp.models import MCPHTTPTransportConfig, MCPServerConfig, MCPServerInspection
from ovid_core.skills import SkillsCapability


def adapt_integration_capability[Deps](source: BaseCapability[Deps]) -> AbstractCapability[Deps] | None:
    capability = _pydantic_ai_capability(source)
    if capability is not None:
        return capability

    if isinstance(source, HistoryProcessorCapability):
        return HistoryProcessorAdapter(source)
    if isinstance(source, CompactionCapability):
        return adapt_compaction_capability(source)
    if isinstance(source, DeferredToolAnswerCapability):
        return adapt_deferred_answer_capability(source)
    if isinstance(source, ProviderCapability):
        return cast(AbstractCapability[Deps], _adapt_provider_capability(source))
    if isinstance(source, MCPServerCapability):
        return cast(AbstractCapability[Deps], _adapt_mcp_capability(source))
    if isinstance(source, SkillsCapability):
        return cast(AbstractCapability[Deps], adapt_skills_capability(source))
    if isinstance(source, RequestBudgetCapability):
        return adapt_request_budget_capability(source)

    return None


def _adapt_provider_capability(source: ProviderCapability[Any]) -> AbstractCapability[Any]:
    config = source.config
    if isinstance(config, ThinkingCapabilityConfig):
        capability = Thinking(effort=config.effort)
    elif isinstance(config, WebSearchCapabilityConfig):
        capability = WebSearch(
            native=True,
            search_context_size=config.search_context_size,
            allowed_domains=_list(config.allowed_domains),
            blocked_domains=_list(config.blocked_domains),
            max_uses=config.max_uses,
            external_web_access=config.external_web_access,
        )
    elif isinstance(config, WebFetchCapabilityConfig):
        capability = WebFetch(
            native=True,
            allowed_domains=_list(config.allowed_domains),
            blocked_domains=_list(config.blocked_domains),
            max_uses=config.max_uses,
            enable_citations=config.enable_citations,
            max_content_tokens=config.max_content_tokens,
        )
    elif isinstance(config, ImageGenerationCapabilityConfig):
        capability = ImageGeneration(
            native=True,
            action=config.action,
            output_format=config.output_format,
            quality=config.quality,
            size=config.size,
        )
    elif isinstance(config, XSearchCapabilityConfig):
        capability = XSearch(
            native=True,
            allowed_x_handles=_list(config.allowed_x_handles),
            excluded_x_handles=_list(config.excluded_x_handles),
            from_date=config.from_date,
            to_date=config.to_date,
            enable_image_understanding=config.enable_image_understanding,
            enable_video_understanding=config.enable_video_understanding,
            include_output=config.include_output,
        )
    elif isinstance(config, ToolSearchCapabilityConfig):
        capability = ToolSearch(strategy=config.strategy, max_results=config.max_results)
    elif isinstance(config, OpenAICompactionCapabilityConfig):
        capability = _openai_compaction(config)
    else:
        capability = _anthropic_compaction(config)

    capability.id = source.id
    capability.description = source.description
    capability.defer_loading = source.defer_loading

    return capability


def _openai_compaction(config: OpenAICompactionCapabilityConfig) -> AbstractCapability[Any]:
    try:
        from pydantic_ai.models.openai import OpenAICompaction
    except ImportError:
        raise AgentConstructionError('OpenAI compaction requires the OpenAI provider integration') from None

    estimated_threshold = config.estimated_token_threshold
    return OpenAICompaction(
        stateless=config.stateless,
        token_threshold=config.token_threshold,
        message_count_threshold=config.message_count_threshold,
        trigger=(
            lambda messages: (
                len(json.dumps(to_jsonable_python(messages), ensure_ascii=False, separators=(',', ':')).encode()) // 4
                > estimated_threshold
            )
        )
        if estimated_threshold is not None
        else None,
    )


def _anthropic_compaction(config: AnthropicCompactionCapabilityConfig) -> AbstractCapability[Any]:
    try:
        from pydantic_ai.models.anthropic import AnthropicCompaction
    except ImportError:
        raise AgentConstructionError('Anthropic compaction requires the Anthropic provider integration') from None

    return AnthropicCompaction(
        token_threshold=config.token_threshold,
        instructions=config.instructions,
        pause_after_compaction=config.pause_after_compaction,
    )


async def inspect_mcp_server(
    config: MCPServerConfig,
    *,
    resolver: CredentialResolver | None = None,
) -> MCPServerInspection:
    source = await create_mcp_capability(config, resolver=resolver)
    try:
        toolset = _mcp_toolset(source)
        async with toolset:
            discovered = await toolset.list_tools()
    except Exception:
        raise AgentConstructionError('MCP server inspection failed') from None

    included = None if config.include_tools is None else frozenset(config.include_tools)
    names = (tool.name for tool in discovered if included is None or tool.name in included)
    prefix = '' if config.namespace is None else f'{config.namespace}_'
    return MCPServerInspection(id=config.id, tools=tuple(f'{prefix}{name}' for name in names))


def _adapt_mcp_capability(source: MCPServerCapability[Any]) -> AbstractCapability[Any]:
    try:
        adapted = _filter_and_namespace(_mcp_toolset(source), source)

        return Capability(
            id=source.id,
            description=source.description,
            defer_loading=source.defer_loading,
            toolsets=(adapted,),
        )
    except Exception:
        raise AgentConstructionError('MCP capability construction failed') from None


def _mcp_toolset(source: MCPServerCapability[Any]) -> MCPToolset[Any]:
    transport = source.config.transport
    if isinstance(transport, MCPHTTPTransportConfig):
        return MCPToolset(
            str(transport.url),
            id=source.id,
            headers=_resolved_values(transport.headers.plain, source._resolved_headers),
            include_instructions=source.config.include_instructions,
        )

    stdio = StdioTransport(
        command=transport.command,
        args=list(transport.args),
        env=_resolved_values(transport.environment.plain, source._resolved_environment),
        cwd=str(transport.cwd) if transport.cwd is not None else None,
        keep_alive=False,
    )
    return MCPToolset(stdio, id=source.id, include_instructions=source.config.include_instructions)


def _filter_and_namespace(
    toolset: AbstractToolset[Any],
    source: MCPServerCapability[Any],
) -> AbstractToolset[Any]:
    include_tools = source.config.include_tools
    if include_tools is not None:
        included = frozenset(include_tools)

        def include_tool(context: RunContext[Any], tool: ToolDefinition) -> bool:
            del context
            return tool.name in included

        toolset = toolset.filtered(include_tool)
    if source.config.namespace is not None:
        toolset = toolset.prefixed(source.config.namespace)

    return toolset


def _resolved_values(plain: dict[str, str], credentials: tuple[tuple[str, Any], ...]) -> dict[str, str] | None:
    values = dict(plain)
    values.update((name, secret.get_secret_value()) for name, secret in credentials)

    return values or None


def _list(values: tuple[str, ...] | None) -> list[str] | None:
    return list(values) if values is not None else None
