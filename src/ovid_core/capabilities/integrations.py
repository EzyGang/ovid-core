from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.models import BaseModel
from ovid_core.read.models import ResourceReadTier
from ovid_core.routing.models import NativeCompactionSupport


type ThinkingEffort = bool | Literal['minimal', 'low', 'medium', 'high', 'xhigh']


class ThinkingCapabilityConfig(BaseModel):
    kind: Literal['thinking'] = 'thinking'
    effort: ThinkingEffort = True


class WebSearchCapabilityConfig(BaseModel):
    kind: Literal['web_search'] = 'web_search'
    strategy: Literal['native', 'local', 'auto'] = 'native'
    search_context_size: Literal['low', 'medium', 'high'] | None = None
    allowed_domains: tuple[str, ...] | None = None
    blocked_domains: tuple[str, ...] | None = None
    max_uses: int | None = Field(default=None, ge=1)
    external_web_access: bool | None = None

    @model_validator(mode='after')
    def validate_strategy(self) -> Self:
        restricted = (
            self.allowed_domains is not None
            or self.blocked_domains is not None
            or self.max_uses is not None
            or self.external_web_access is False
        )
        if self.strategy != 'native' and restricted:
            raise ValueError(
                'web search domain lists, max_uses and external_web_access=False require the native strategy'
            )
        if self.strategy == 'local' and self.search_context_size is not None:
            raise ValueError('local web search cannot use search_context_size')

        return self


class WebFetchCapabilityConfig(BaseModel):
    kind: Literal['web_fetch'] = 'web_fetch'
    strategy: Literal['native', 'local', 'auto'] = 'native'
    allowed_domains: tuple[str, ...] | None = None
    blocked_domains: tuple[str, ...] | None = None
    max_uses: int | None = Field(default=None, ge=1)
    enable_citations: bool | None = None
    max_content_tokens: int | None = Field(default=None, ge=1)
    read_tier: ResourceReadTier = 'ask'

    @model_validator(mode='after')
    def validate_strategy(self) -> Self:
        if self.strategy != 'native' and self.max_uses is not None:
            raise ValueError('web fetch max_uses requires the native strategy')
        if self.strategy == 'local' and (self.enable_citations is not None or self.max_content_tokens is not None):
            raise ValueError('local web fetch cannot use enable_citations or max_content_tokens')
        if self.strategy == 'native' and self.read_tier == 'automatic':
            raise ValueError('web fetch read_tier requires the local or auto strategy')

        return self


class ImageGenerationCapabilityConfig(BaseModel):
    kind: Literal['image_generation'] = 'image_generation'
    action: Literal['generate', 'edit', 'auto'] | None = None
    output_format: Literal['png', 'webp', 'jpeg'] | None = None
    quality: Literal['low', 'medium', 'high', 'auto'] | None = None
    size: Literal['auto', '1024x1024', '1024x1536', '1536x1024', '512', '1K', '2K', '4K'] | None = None


class XSearchCapabilityConfig(BaseModel):
    kind: Literal['x_search'] = 'x_search'
    allowed_x_handles: tuple[str, ...] | None = None
    excluded_x_handles: tuple[str, ...] | None = None
    from_date: datetime | None = None
    to_date: datetime | None = None
    enable_image_understanding: bool | None = None
    enable_video_understanding: bool | None = None
    include_output: bool | None = None


class ToolSearchCapabilityConfig(BaseModel):
    kind: Literal['tool_search'] = 'tool_search'
    strategy: Literal['keywords', 'bm25', 'regex'] | None = None
    max_results: int = Field(default=10, ge=1)


class CodeModeCapabilityConfig(BaseModel):
    kind: Literal['code_mode'] = 'code_mode'
    tools: Literal['read_only', 'no_approval'] = 'read_only'
    max_tool_calls: PositiveInt = 100
    max_duration_seconds: PositiveFloat = 30
    max_memory_bytes: PositiveInt = 268_435_456


class OpenAICompactionCapabilityConfig(BaseModel):
    kind: Literal['openai_compaction'] = 'openai_compaction'
    stateless: bool | None = None
    token_threshold: int | None = Field(default=None, ge=1)
    message_count_threshold: int | None = Field(default=None, ge=1)
    estimated_token_threshold: int | None = Field(default=None, ge=1)

    @model_validator(mode='after')
    def validate_mode(self) -> Self:
        if self.stateless and self.token_threshold is not None:
            raise ValueError('stateless OpenAI compaction cannot use token_threshold')
        if (
            self.stateless is not None
            and not self.stateless
            and (self.message_count_threshold is not None or self.estimated_token_threshold is not None)
        ):
            raise ValueError('stateful OpenAI compaction cannot use stateless thresholds')
        if self.message_count_threshold is not None and self.estimated_token_threshold is not None:
            raise ValueError('stateless OpenAI compaction accepts one threshold')
        if self.stateless and self.message_count_threshold is None and self.estimated_token_threshold is None:
            raise ValueError('stateless OpenAI compaction requires a threshold')

        return self


class AnthropicCompactionCapabilityConfig(BaseModel):
    kind: Literal['anthropic_compaction'] = 'anthropic_compaction'
    token_threshold: int = Field(default=150_000, ge=50_000)
    instructions: str | None = None
    pause_after_compaction: bool = False


def create_native_compaction_config(
    support: NativeCompactionSupport | None, *, token_threshold: int | None
) -> OpenAICompactionCapabilityConfig | AnthropicCompactionCapabilityConfig | None:
    """Return the compaction of the provider for `AgentBuildContext.native_compaction`, or `None` without support.

    Without a threshold, only OpenAI selects one itself. Anthropic accepts no threshold below 50,000 tokens.
    Nobody tested the result for a gateway or a reseller, for example OpenRouter or Bedrock, with a real account.
    """
    if support == 'openai':
        return OpenAICompactionCapabilityConfig(token_threshold=token_threshold)
    if support is None or token_threshold is None:
        return None
    if support == 'openai_stateless':
        return OpenAICompactionCapabilityConfig(stateless=True, estimated_token_threshold=token_threshold)

    return AnthropicCompactionCapabilityConfig(token_threshold=token_threshold) if token_threshold >= 50_000 else None


type ProviderCapabilityConfig = Annotated[
    ThinkingCapabilityConfig
    | WebSearchCapabilityConfig
    | WebFetchCapabilityConfig
    | ImageGenerationCapabilityConfig
    | XSearchCapabilityConfig
    | ToolSearchCapabilityConfig
    | CodeModeCapabilityConfig
    | OpenAICompactionCapabilityConfig
    | AnthropicCompactionCapabilityConfig,
    Field(discriminator='kind'),
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderCapability[Deps](BaseCapability[Deps]):
    """Turn on one provider integration. The adapter builds the Pydantic AI capability from `config`.

    A `WebFetchCapabilityConfig` with the `local` or `auto` strategy contributes the `http` and `https` schemes.
    """

    config: ProviderCapabilityConfig
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from ovid_core.adapters.pydantic_ai.web_read import build_web_scheme_handlers

        config = self.config
        schemes = (
            build_web_scheme_handlers(config)
            if isinstance(config, WebFetchCapabilityConfig) and config.strategy != 'native'
            else ()
        )
        object.__setattr__(self, 'contributions', CapabilityContributions[Deps](resource_schemes=schemes))
