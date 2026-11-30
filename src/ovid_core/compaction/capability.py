from collections.abc import Callable
from dataclasses import dataclass, field

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.messages.models import AgentMessage
from ovid_core.routing.models import ModelHandle, ModelRef


type SummaryAugmenter = Callable[[tuple[AgentMessage, ...]], str]


@dataclass(frozen=True, slots=True, kw_only=True)
class CompactionCapability[Deps](BaseCapability[Deps]):
    """Summarize the older messages before a model request when the history is larger than the trigger.

    Set exactly one of `trigger_ratio` and `trigger_tokens`.
    Set at most one of `keep_tokens` and `keep_messages`. When you set neither, the compaction keeps 20 messages.
    `AgentFactory.prepare` resolves `summarizer` through the model factory.
    """

    summarizer: ModelRef | None = None
    trigger_ratio: float | None = None
    trigger_tokens: int | None = None
    context_window: int | None = None
    keep_tokens: int | None = None
    keep_messages: int | None = None
    summary_prompt: str | None = None
    summary_augmenters: tuple[SummaryAugmenter, ...] = ()
    _summarizer: ModelHandle | None = field(default=None, repr=False)
    contributions: CapabilityContributions[Deps] = field(default=CapabilityContributions(), init=False, repr=False)

    def __post_init__(self) -> None:
        if (self.trigger_ratio is None) == (self.trigger_tokens is None):
            raise ValueError('compaction requires exactly one of trigger_ratio and trigger_tokens')
        if self.trigger_ratio is not None and not 0 < self.trigger_ratio <= 1:
            raise ValueError('compaction trigger_ratio must be greater than 0 and at most 1')
        if self.context_window is not None and self.trigger_ratio is None:
            raise ValueError('compaction context_window requires trigger_ratio')
        if any(value is not None and value < 1 for value in (self.trigger_tokens, self.context_window)):
            raise ValueError('compaction trigger_tokens and context_window must be positive')
        if self.keep_tokens is not None and self.keep_messages is not None:
            raise ValueError('compaction accepts at most one of keep_tokens and keep_messages')
        if any(value is not None and value < 0 for value in (self.keep_tokens, self.keep_messages)):
            raise ValueError('compaction keep_tokens and keep_messages must not be negative')
        if self.summary_prompt is not None and '{messages}' not in self.summary_prompt:
            raise ValueError('compaction summary_prompt must contain a {messages} placeholder')
