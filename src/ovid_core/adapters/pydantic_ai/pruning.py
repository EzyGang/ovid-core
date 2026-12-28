from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, get_args

from pydantic_ai import CapabilityEvent, RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.settings import ModelSettings
from pydantic_ai_harness.compaction import estimate_token_count, resolve_context_window

from ovid_core.adapters.pydantic_ai.agent_compaction import AgentCompactionAdapter
from ovid_core.adapters.pydantic_ai.compaction import OvidSummarizingCompaction
from ovid_core.adapters.pydantic_ai.history import HistoryProcessorAdapter
from ovid_core.adapters.pydantic_ai.messages import convert_message_from_pydantic, convert_messages_to_pydantic
from ovid_core.capabilities.prompt_cache import PromptCacheRoute
from ovid_core.compaction.planning import PrunePlan, apply_prune, plan_prune
from ovid_core.compaction.pruning import ContextPruningCapability, PrunedResult, PruneGate, PruneOutcome
from ovid_core.messages.models import AgentMessage, ToolReturnPart
from ovid_core.runtime.identifiers import ConversationId


@dataclass(kw_only=True)
class ContextPrunedEvent(CapabilityEvent, namespace='context_pruning', name='applied'):
    """Report one prune. `rewritten_tokens` estimates the prompt tokens from the first changed message to the end."""

    gate: PruneGate
    superseded: int
    aged: int
    tokens_before: int
    tokens_after: int
    rewritten_tokens: int
    first_changed_index: int


class ContextPruningAdapter[Deps](AbstractCapability[Deps]):
    """Prune before each model request, before the history processors and the summarizing compaction run."""

    def __init__(self, source: ContextPruningCapability[Deps], context_window: int | None) -> None:
        self.id, self.description, self.defer_loading = source.id, source.description, source.defer_loading
        self._settings = source
        self._context_window = context_window

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(wraps=(HistoryProcessorAdapter, OvidSummarizingCompaction, AgentCompactionAdapter))

    async def before_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        settings = self._settings
        model = request_context.model
        window = self._context_window or resolve_context_window(model)
        if not settings.automatic or window is None:
            return request_context

        upstream = request_context.messages
        history = [convert_message_from_pydantic(message) for message in upstream]
        last = next((message for message in reversed(upstream) if isinstance(message, ModelResponse)), None)
        route_changed = last is not None and (
            (last.provider_name is not None and last.provider_name != model.system)
            or not (last.model_name or '').startswith(model.model_name)
            and not model.model_name.startswith(last.model_name or '')
        )
        plan = plan_prune(
            history,
            now=datetime.now(UTC),
            route_changed=route_changed,
            manual=False,
            context_window=window,
            stubs=settings.stubs,
            estimate=_estimate,
            cache_lifetime_seconds=_resolve_cache_lifetime(request_context.model_settings),
        )
        if not plan.edits:
            return request_context

        await _store_originals(settings, ConversationId.model_validate(ctx.conversation_id), history, plan)
        messages = list(upstream)
        for edit in plan.edits:
            message = messages[edit.message_index]
            parts = list(message.parts)
            parts[edit.part_index] = replace(parts[edit.part_index], content=edit.placeholder, metadata=edit.metadata)
            messages[edit.message_index] = replace(message, parts=parts)
        ctx.messages[:] = messages
        await ctx.emit(ContextPrunedEvent(**_build_outcome(plan, ()).model_dump(exclude={'messages'})))

        return replace(request_context, messages=messages)


async def prune_now(
    capability: ContextPruningCapability[Any],
    *,
    conversation_id: ConversationId,
    messages: Sequence[AgentMessage],
    now: datetime,
    context_window: int,
) -> PruneOutcome:
    """Prune every superseded read and every aged result outside the protected tail, without a trigger or a minimum.

    `context_window` is the window of the model that receives the history. It sets the size of the protected tail.
    The originals go into the store of the capability before the history changes.
    """
    plan = plan_prune(
        messages,
        now=now,
        route_changed=False,
        manual=True,
        context_window=context_window,
        stubs=capability.stubs,
        estimate=_estimate,
    )
    await _store_originals(capability, conversation_id, messages, plan)

    return _build_outcome(plan, apply_prune(messages, plan))


def _resolve_cache_lifetime(model_settings: ModelSettings | None) -> float:
    values = dict(model_settings or {})
    routes = get_args(PromptCacheRoute.__value__)
    return 3_600.0 if any(values.get(f'{route}_cache_messages') == '1h' for route in routes) else 300.0


def _estimate(message: AgentMessage) -> int:
    return estimate_token_count(convert_messages_to_pydantic((message,)))


async def _store_originals(
    settings: ContextPruningCapability[Any],
    conversation_id: ConversationId,
    messages: Sequence[AgentMessage],
    plan: PrunePlan,
) -> None:
    for edit in plan.edits:
        part = messages[edit.message_index].parts[edit.part_index]
        assert isinstance(part, ToolReturnPart)
        original = PrunedResult(
            tool_call_id=part.tool_call_id, tool_name=part.tool_name, content=part.content, metadata=part.metadata
        )
        await settings.originals.put(conversation_id, original)


def _build_outcome(plan: PrunePlan, messages: tuple[AgentMessage, ...]) -> PruneOutcome:
    superseded = sum(edit.reason == 'superseded' for edit in plan.edits)

    return PruneOutcome(
        messages=messages,
        gate=plan.gate,
        superseded=superseded,
        aged=len(plan.edits) - superseded,
        tokens_before=plan.tokens_before,
        tokens_after=max(plan.tokens_before - plan.reclaimed_tokens, 0),
        rewritten_tokens=plan.rewritten_tokens,
        first_changed_index=plan.edits[0].message_index if plan.edits else None,
    )
