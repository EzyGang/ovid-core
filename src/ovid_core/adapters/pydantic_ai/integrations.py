from typing import Any, cast

from pydantic_ai.capabilities import AbstractCapability, ImageGeneration, Thinking, ToolSearch, XSearch

from ovid_core.adapters.pydantic_ai._code_mode import CodeModeAdapter
from ovid_core.adapters.pydantic_ai._deferred_tools import adapt_deferred_answer_capability
from ovid_core.adapters.pydantic_ai.budget import adapt_request_budget_capability
from ovid_core.adapters.pydantic_ai.capabilities import _unwrap_pydantic_ai_capability
from ovid_core.adapters.pydantic_ai.compaction import adapt_compaction_capability
from ovid_core.adapters.pydantic_ai.history import HistoryProcessorAdapter
from ovid_core.adapters.pydantic_ai.mcp import adapt_mcp_capability
from ovid_core.adapters.pydantic_ai.messages import convert_message_from_pydantic
from ovid_core.adapters.pydantic_ai.output_limits import ToolOutputLimitsAdapter
from ovid_core.adapters.pydantic_ai.pruning import ContextPruningAdapter
from ovid_core.adapters.pydantic_ai.skills import adapt_skills_capability
from ovid_core.adapters.pydantic_ai.web import adapt_web_fetch, adapt_web_search, convert_to_optional_list
from ovid_core.capabilities.base import BaseCapability
from ovid_core.capabilities.budget import RequestBudgetCapability
from ovid_core.capabilities.deferred import DeferredToolAnswerCapability
from ovid_core.capabilities.history import HistoryProcessorCapability
from ovid_core.capabilities.integrations import (
    AnthropicCompactionCapabilityConfig,
    CodeModeCapabilityConfig,
    ImageGenerationCapabilityConfig,
    OpenAICompactionCapabilityConfig,
    ProviderCapability,
    ThinkingCapabilityConfig,
    ToolSearchCapabilityConfig,
    WebFetchCapabilityConfig,
    WebSearchCapabilityConfig,
    XSearchCapabilityConfig,
)
from ovid_core.capabilities.output_limits import ToolOutputLimitsCapability
from ovid_core.compaction.capability import CompactionCapability
from ovid_core.compaction.pruning import ContextPruningCapability
from ovid_core.compaction.summarizing import estimate_context_tokens
from ovid_core.errors import AgentConstructionError
from ovid_core.mcp.capability import MCPServerCapability
from ovid_core.redaction import SecretRedactor
from ovid_core.skills import SkillsCapability


def adapt_integration_capability[Deps](
    source: BaseCapability[Deps],
    *,
    redactor: SecretRedactor = SecretRedactor(),
    context_window: int | None = None,
) -> AbstractCapability[Deps] | None:
    capability = _unwrap_pydantic_ai_capability(source)
    if capability is not None:
        return capability

    if isinstance(source, HistoryProcessorCapability):
        return HistoryProcessorAdapter(source)
    if isinstance(source, CompactionCapability):
        return adapt_compaction_capability(source, context_window)
    if isinstance(source, ContextPruningCapability):
        return ContextPruningAdapter(source, context_window)
    if isinstance(source, DeferredToolAnswerCapability):
        return adapt_deferred_answer_capability(source)
    if isinstance(source, ProviderCapability):
        return cast(AbstractCapability[Deps], _adapt_provider_capability(source, redactor))
    if isinstance(source, MCPServerCapability):
        return cast(AbstractCapability[Deps], adapt_mcp_capability(source))
    if isinstance(source, SkillsCapability):
        return cast(AbstractCapability[Deps], adapt_skills_capability(source))
    if isinstance(source, RequestBudgetCapability):
        return adapt_request_budget_capability(source)
    if isinstance(source, ToolOutputLimitsCapability):
        return ToolOutputLimitsAdapter(source)

    return None


def _adapt_provider_capability(source: ProviderCapability[Any], redactor: SecretRedactor) -> AbstractCapability[Any]:
    config = source.config
    if isinstance(config, ThinkingCapabilityConfig):
        capability = Thinking(effort=config.effort)
    elif isinstance(config, WebSearchCapabilityConfig):
        capability = adapt_web_search(config)
    elif isinstance(config, WebFetchCapabilityConfig):
        capability = adapt_web_fetch(config)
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
            allowed_x_handles=convert_to_optional_list(config.allowed_x_handles),
            excluded_x_handles=convert_to_optional_list(config.excluded_x_handles),
            from_date=config.from_date,
            to_date=config.to_date,
            enable_image_understanding=config.enable_image_understanding,
            enable_video_understanding=config.enable_video_understanding,
            include_output=config.include_output,
        )
    elif isinstance(config, ToolSearchCapabilityConfig):
        capability = ToolSearch(strategy=config.strategy, max_results=config.max_results)
    elif isinstance(config, CodeModeCapabilityConfig):
        capability = CodeModeAdapter[Any](config=config, redactor=redactor)
    elif isinstance(config, OpenAICompactionCapabilityConfig):
        capability = _build_openai_compaction(config)
    else:
        capability = _build_anthropic_compaction(config)

    capability.id = source.id
    capability.description = source.description
    capability.defer_loading = source.defer_loading

    return capability


def _build_openai_compaction(config: OpenAICompactionCapabilityConfig) -> AbstractCapability[Any]:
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
                estimate_context_tokens(tuple(map(convert_message_from_pydantic, messages))) > estimated_threshold
            )
        )
        if estimated_threshold is not None
        else None,
    )


def _build_anthropic_compaction(config: AnthropicCompactionCapabilityConfig) -> AbstractCapability[Any]:
    try:
        from pydantic_ai.models.anthropic import AnthropicCompaction
    except ImportError:
        raise AgentConstructionError('Anthropic compaction requires the Anthropic provider integration') from None

    return AnthropicCompaction(
        token_threshold=config.token_threshold,
        instructions=config.instructions,
        pause_after_compaction=config.pause_after_compaction,
    )
