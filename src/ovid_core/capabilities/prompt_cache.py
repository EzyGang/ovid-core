from dataclasses import dataclass, field
from typing import Literal

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions, CapabilityModelSettings


type PromptCacheRoute = Literal['anthropic', 'bedrock', 'openrouter']
type PromptCacheTTL = Literal['5m', '1h']


@dataclass(frozen=True, slots=True, kw_only=True)
class AnthropicPromptCacheCapability[Deps](BaseCapability[Deps]):
    """Put Claude cache marks on the tool definitions, the system prompt and the latest turn.

    `route` selects the Pydantic AI model class that sends the request.
    Use `anthropic` for the Anthropic API, Claude on Vertex AI and the Claude subscription.
    """

    id: str = 'anthropic-prompt-cache'
    route: PromptCacheRoute
    ttl: PromptCacheTTL = '5m'
    contributions: CapabilityContributions[Deps] = field(default=CapabilityContributions(), init=False, repr=False)

    def __post_init__(self) -> None:
        prefix = self.route
        latest_turn = 'anthropic_cache' if prefix == 'anthropic' else f'{prefix}_cache_messages'
        values = {
            f'{prefix}_cache_tool_definitions': self.ttl,
            f'{prefix}_cache_instructions': self.ttl,
            latest_turn: self.ttl,
        }
        settings = CapabilityModelSettings(values=dict(values))
        object.__setattr__(self, 'contributions', CapabilityContributions[Deps](model_settings=settings))
