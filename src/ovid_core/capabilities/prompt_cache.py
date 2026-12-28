from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions, CapabilityModelSettings
from ovid_core.routing.models import PromptCacheSupport
from ovid_core.runtime.context import RunContext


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
        values = {
            f'{prefix}_cache_tool_definitions': self.ttl,
            f'{prefix}_cache_instructions': self.ttl,
            f'{prefix}_cache_messages': self.ttl,
        }
        settings = CapabilityModelSettings(values=values)
        object.__setattr__(self, 'contributions', CapabilityContributions[Deps](model_settings=settings))


def _build_cache_key_settings[Deps](ctx: RunContext[Deps]) -> CapabilityModelSettings:
    key = sha256(str(ctx.conversation_id).encode()).hexdigest()
    return CapabilityModelSettings(values={'openai_prompt_cache_key': key})


@dataclass(frozen=True, slots=True, kw_only=True)
class OpenAIPromptCacheKeyCapability[Deps](BaseCapability[Deps]):
    """Send one OpenAI `prompt_cache_key` for each conversation.

    OpenAI uses the key to route requests with the same prefix to the same cache. The key is a hash, so the
    provider does not receive the conversation ID.
    """

    id: str = 'openai-prompt-cache-key'
    contributions: CapabilityContributions[Deps] = field(
        default=CapabilityContributions(model_settings=_build_cache_key_settings), init=False, repr=False
    )


def create_prompt_cache_capability[Deps](
    support: PromptCacheSupport | None, *, ttl: PromptCacheTTL = '5m'
) -> AnthropicPromptCacheCapability[Deps] | OpenAIPromptCacheKeyCapability[Deps] | None:
    """Return the prompt cache for `AgentBuildContext.prompt_cache`, or `None` for a model without support.

    OpenAI selects the lifetime itself, so `ttl` applies only to Claude models.
    Nobody tested the result for a gateway or a reseller, for example OpenRouter or Bedrock, with a real account.
    """
    if support is None:
        return None
    if support == 'openai':
        return OpenAIPromptCacheKeyCapability[Deps]()

    return AnthropicPromptCacheCapability[Deps](route=support, ttl=ttl)
