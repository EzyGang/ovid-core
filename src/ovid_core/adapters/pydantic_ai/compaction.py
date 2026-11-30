import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import CompactionPart, ModelMessage
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import SummarizingCompaction, compact_now, estimate_token_count

from ovid_core.adapters.pydantic_ai.messages import keep_app_entries, message_from_pydantic, messages_to_pydantic
from ovid_core.adapters.pydantic_ai.models import _resolve_model
from ovid_core.adapters.pydantic_ai.routing import _route_primary
from ovid_core.adapters.pydantic_ai.usage import aggregate_usage_from_pydantic
from ovid_core.compaction.capability import CompactionCapability, SummaryAugmenter
from ovid_core.compaction.models import CompactionResult
from ovid_core.errors import AgentConstructionError
from ovid_core.messages.models import AgentMessage
from ovid_core.routing.models import ModelHandle
from ovid_core.usage.models import Usage


@dataclass(kw_only=True)
class CompactionStartedEvent(CapabilityEvent, namespace='compaction', name='started'):
    messages: int
    tokens: int


@dataclass(kw_only=True)
class CompactionCompletedEvent(CapabilityEvent, namespace='compaction', name='completed'):
    tokens: int
    usage: Usage


@dataclass(kw_only=True)
class OvidSummarizingCompaction[Deps](SummarizingCompaction[Deps]):
    """Summarize with a model of the Ovid model factory, and add the text of the augmenters to the summary.

    In a run, the summary run has its own usage, and the `compaction.completed` event reports it.
    The run result usage holds only the usage of the run messages.
    """

    summarizer: ModelHandle | None = None
    augmenters: tuple[SummaryAugmenter, ...] = ()
    in_run: bool = True

    async def compact(self, messages: list[ModelMessage], ctx: RunContext[Deps]) -> list[ModelMessage]:
        if not self.in_run:
            return await self._summarized(messages, ctx)

        await ctx.emit(CompactionStartedEvent(messages=len(messages), tokens=estimate_token_count(messages)))
        usage = RunUsage()
        compacted = await self._summarized(messages, replace(ctx, usage=usage))
        completed = CompactionCompletedEvent(
            tokens=estimate_token_count(compacted), usage=aggregate_usage_from_pydantic(usage)
        )
        await ctx.emit(completed)

        return compacted

    async def _summarized(self, messages: list[ModelMessage], ctx: RunContext[Deps]) -> list[ModelMessage]:
        strategy = self
        if self.summarizer is not None:
            strategy = copy.copy(self)
            strategy.model = _route_primary(await _resolve_model(self.summarizer))
        summarized = await super(OvidSummarizingCompaction, strategy).compact(messages, ctx)

        return _augmented(messages, summarized, self.augmenters)


@dataclass(frozen=True, slots=True)
class ManualCompaction:
    """Compact a history outside a run with the strategy that the agent mounts."""

    strategy: OvidSummarizingCompaction[Any]
    model: ModelHandle

    async def __call__(self, messages: tuple[AgentMessage, ...], *, instructions: str | None) -> CompactionResult:
        strategy = copy.copy(self.strategy)
        strategy.in_run = False
        sent = list(messages_to_pydantic(messages))
        usage = RunUsage()
        model = _route_primary(await _resolve_model(self.model))

        compacted = await compact_now(strategy, sent, model=model, focus=instructions, usage=usage)

        return CompactionResult(
            history=keep_app_entries(messages, sent, compacted),
            tokens_before=estimate_token_count(sent),
            tokens_after=estimate_token_count(compacted),
            usage=aggregate_usage_from_pydantic(usage),
        )


def adapt_compaction_capability[Deps](source: CompactionCapability[Deps]) -> OvidSummarizingCompaction[Deps]:
    if source.summarizer is not None and source._summarizer is None:
        raise AgentConstructionError('AgentFactory.prepare must resolve the compaction summarizer')

    options: dict[str, Any] = {}
    if source.keep_messages is not None:
        options['keep_messages'] = source.keep_messages
    if source.summary_prompt is not None:
        options['summary_prompt'] = source.summary_prompt

    return OvidSummarizingCompaction[Deps](
        id=source.id,
        description=source.description,
        defer_loading=source.defer_loading,
        max_tokens=source.trigger_tokens,
        max_fraction=source.trigger_ratio,
        context_window=source.context_window,
        keep_tokens=source.keep_tokens,
        summarizer=source._summarizer,
        augmenters=source.summary_augmenters,
        **options,
    )


def manual_compaction(capabilities: Sequence[AbstractCapability[Any]], model: ModelHandle) -> ManualCompaction | None:
    strategies = [capability for capability in capabilities if isinstance(capability, OvidSummarizingCompaction)]
    if len(strategies) > 1:
        raise AgentConstructionError('an agent accepts only one compaction capability')

    return ManualCompaction(strategy=strategies[0], model=model) if strategies else None


def _augmented(
    messages: list[ModelMessage],
    compacted: list[ModelMessage],
    augmenters: tuple[SummaryAugmenter, ...],
) -> list[ModelMessage]:
    kept = {id(message) for message in compacted}
    summarized = tuple(message_from_pydantic(message) for message in messages if id(message) not in kept)
    text = '\n\n'.join(filter(None, (augmenter(summarized) for augmenter in augmenters)))
    if not text:
        return compacted

    original = {id(message) for message in messages}
    return [
        message
        if id(message) in original
        else replace(
            message,
            parts=[
                replace(part, content=f'{part.content}\n\n{text}') if isinstance(part, CompactionPart) else part
                for part in message.parts
            ],
        )
        for message in compacted
    ]
