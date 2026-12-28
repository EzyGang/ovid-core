import copy
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest
from pydantic_ai.capabilities import CompactionResult as PydanticCompactionResult
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.compaction import (
    SummarizingCompaction,
    compact_now,
    estimate_context_tokens,
    estimate_token_count,
)

from ovid_core.adapters.pydantic_ai._events import CompactionCompletedEvent, CompactionStartedEvent
from ovid_core.adapters.pydantic_ai.agent_compaction import AgentCompactionAdapter, resolve_window
from ovid_core.adapters.pydantic_ai.messages import (
    convert_message_from_pydantic,
    convert_messages_to_pydantic,
    keep_app_entries,
)
from ovid_core.adapters.pydantic_ai.models import _resolve_model
from ovid_core.adapters.pydantic_ai.routing import _get_route_primary
from ovid_core.adapters.pydantic_ai.usage import convert_aggregate_usage_from_pydantic
from ovid_core.compaction.capability import CompactionCapability
from ovid_core.compaction.models import CompactionResult
from ovid_core.compaction.summarizing import AgentSummarizer, SummaryAugmenter
from ovid_core.errors import AgentConstructionError
from ovid_core.messages.models import AgentMessage
from ovid_core.routing.models import ModelHandle


@dataclass(kw_only=True)
class OvidSummarizingCompaction[Deps](SummarizingCompaction[Deps]):
    """Summarize with a model of the Ovid model factory, and add the text of the augmenters to the summary.

    The capability requests its own compaction when the request is larger than the trigger.
    In a run, the summary run has its own usage, and the `compaction.completed` event reports it.
    The run result usage holds only the usage of the model requests of the run.
    """

    summarizer: ModelHandle | None = None
    augmenters: tuple[SummaryAugmenter, ...] = ()
    trigger_tokens: int | None = None
    trigger_ratio: float = 1.0
    context_window: int | None = None
    automatic: bool = True
    in_run: bool = True

    async def prepare_model_request(
        self, ctx: RunContext[Deps], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self.automatic:
            return request_context

        limit = self.trigger_tokens
        if limit is None:
            limit = int(resolve_window(self.context_window, request_context.model) * self.trigger_ratio)
        tokens = estimate_context_tokens(
            request_context.messages, model_request_parameters=request_context.model_request_parameters
        )
        if tokens > limit:
            ctx.request_compaction(reason='threshold', capability=self)

        return request_context

    async def compact_history(
        self, ctx: RunContext[Deps], request: CompactionRequest
    ) -> PydanticCompactionResult | None:
        if not self.in_run:
            return await self._summarize_history(ctx, request)
        if not self.automatic:
            return None

        messages = request.messages
        await ctx.emit(CompactionStartedEvent(messages=len(messages), tokens=estimate_token_count(messages)))
        usage = RunUsage()
        result = await self._summarize_history(replace(ctx, usage=usage), request)
        if result is not None:
            messages = result.messages
            usage.incr(result.usage)
            result = replace(result, usage=RequestUsage())
        completed = CompactionCompletedEvent(
            tokens=estimate_token_count(messages), usage=convert_aggregate_usage_from_pydantic(usage)
        )
        await ctx.emit(completed)

        return result

    async def _summarize_history(
        self, ctx: RunContext[Deps], request: CompactionRequest
    ) -> PydanticCompactionResult | None:
        strategy = self
        if self.summarizer is not None:
            strategy = copy.copy(self)
            strategy.model = _get_route_primary(await _resolve_model(self.summarizer))
        result = await super(OvidSummarizingCompaction, strategy).compact_history(ctx, request)
        if result is None:
            return None

        return _augment_summary(request.messages, result, self.augmenters)


@dataclass(frozen=True, slots=True)
class ManualCompaction:
    """Compact a history outside a run with the strategy that the agent mounts."""

    strategy: OvidSummarizingCompaction[Any]
    model: ModelHandle

    async def __call__(self, messages: tuple[AgentMessage, ...], instructions: str | None) -> CompactionResult:
        strategy = copy.copy(self.strategy)
        strategy.in_run = False
        sent = list(convert_messages_to_pydantic(messages))
        usage = RunUsage()
        model = _get_route_primary(await _resolve_model(self.model))

        compacted = await compact_now(strategy, sent, model=model, focus=instructions, usage=usage)

        return CompactionResult(
            history=keep_app_entries(messages, sent, compacted),
            tokens_before=estimate_token_count(sent),
            tokens_after=estimate_token_count(compacted),
            usage=convert_aggregate_usage_from_pydantic(usage),
            compacted=compacted is not sent,
        )


def adapt_compaction_capability[Deps](
    source: CompactionCapability[Deps], context_window: int | None
) -> OvidSummarizingCompaction[Deps] | AgentCompactionAdapter[Deps]:
    context_window = source.context_window or context_window
    if isinstance(source.summarizer, AgentSummarizer):
        return AgentCompactionAdapter(source, source.summarizer, context_window)
    if source.summarizer is not None and source._summarizer is None:
        raise AgentConstructionError('AgentFactory.prepare must resolve the compaction summarizer')

    options: dict[str, Any] = {}
    if source.trigger_ratio is not None:
        options['trigger_ratio'] = source.trigger_ratio
    if source.keep_messages is not None:
        options['keep_messages'] = source.keep_messages
    if source.summary_prompt is not None:
        options['summary_prompt'] = source.summary_prompt

    return OvidSummarizingCompaction[Deps](
        id=source.id,
        description=source.description,
        defer_loading=source.defer_loading,
        trigger_tokens=source.trigger_tokens,
        context_window=context_window,
        automatic=source.automatic,
        keep_tokens=source.keep_tokens,
        summarizer=source._summarizer,
        augmenters=source.summary_augmenters,
        **options,
    )


def find_manual_compaction(
    capabilities: Sequence[AbstractCapability[Any]], model: ModelHandle
) -> Callable[[tuple[AgentMessage, ...], str | None], Awaitable[CompactionResult]] | None:
    strategies = [
        capability
        for capability in capabilities
        if isinstance(capability, OvidSummarizingCompaction | AgentCompactionAdapter)
    ]
    if len(strategies) > 1:
        raise AgentConstructionError('an agent accepts only one compaction capability')
    if not strategies:
        return None

    strategy = strategies[0]
    if isinstance(strategy, AgentCompactionAdapter):
        return strategy.compact
    return ManualCompaction(strategy=strategy, model=model)


def _augment_summary(
    messages: list[ModelMessage],
    result: PydanticCompactionResult,
    augmenters: tuple[SummaryAugmenter, ...],
) -> PydanticCompactionResult:
    kept = {id(message) for message in result.messages}
    summarized = tuple(convert_message_from_pydantic(message) for message in messages if id(message) not in kept)
    text = '\n\n'.join(filter(None, (augmenter(summarized) for augmenter in augmenters)))
    if not text:
        return result

    summary = replace(result.part, content=f'{result.part.content}\n\n{text}')
    compacted = [
        replace(message, parts=[summary if part is result.part else part for part in message.parts])
        if any(part is result.part for part in message.parts)
        else message
        for message in result.messages
    ]

    return replace(result, messages=compacted, part=summary)
