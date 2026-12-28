import logging

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CompactionRequest
from pydantic_ai.capabilities import CompactionResult as PydanticCompactionResult
from pydantic_ai.messages import CompactionPart
from pydantic_ai.models import AbstractModel, ModelRequestContext
from pydantic_ai_harness.compaction import DEFAULT_CONTEXT_WINDOW, resolve_context_window

from ovid_core.adapters.pydantic_ai._events import CompactionCompletedEvent, CompactionStartedEvent
from ovid_core.adapters.pydantic_ai.messages import convert_message_from_pydantic, convert_message_to_pydantic
from ovid_core.compaction.capability import CompactionCapability
from ovid_core.compaction.models import CompactionResult
from ovid_core.compaction.prepared import PreparedSummary
from ovid_core.compaction.summarizing import AgentSummarizer, build_compaction_result, estimate_context_tokens
from ovid_core.errors import OvidCoreError
from ovid_core.messages.models import AgentMessage
from ovid_core.runtime.identifiers import ConversationId


logger = logging.getLogger(__name__)


class AgentCompactionAdapter[Deps](AbstractCapability[Deps]):
    """Compact a history with the summary agent of the application, in a run and outside a run."""

    def __init__(
        self, source: CompactionCapability[Deps], summarizer: AgentSummarizer, context_window: int | None
    ) -> None:
        self.id, self.description, self.defer_loading = source.id, source.description, source.defer_loading
        self._settings = source
        self._summarizer = summarizer
        self._context_window = context_window

    async def prepare_model_request(
        self, ctx: RunContext[Deps], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        if not self._settings.automatic:
            return request_context

        messages = tuple(convert_message_from_pydantic(message) for message in request_context.messages)
        tokens = estimate_context_tokens(messages)
        window = resolve_window(self._context_window, request_context.model)
        limit = self._settings.trigger_tokens or int(window * (self._settings.trigger_ratio or 1))
        prepared = self._summarizer.prepared
        if tokens > limit:
            ctx.request_compaction(reason='threshold', capability=self)
        elif prepared is not None and tokens >= limit - min(32_000, max(8_192, limit // 8)):
            conversation_id = ConversationId.model_validate(ctx.conversation_id)
            if not prepared.has_pass(conversation_id):
                prepared.start_pass(conversation_id, self._prepare_summary(messages))

        return request_context

    async def compact_history(
        self, ctx: RunContext[Deps], request: CompactionRequest
    ) -> PydanticCompactionResult | None:
        # Pydantic AI also asks for a compaction when the provider refuses a request that is too large.
        if not self._settings.automatic:
            return None

        messages = tuple(convert_message_from_pydantic(message) for message in request.messages)
        await ctx.emit(CompactionStartedEvent(messages=len(messages), tokens=estimate_context_tokens(messages)))
        window = resolve_window(self._context_window, request.conversation_request.model)
        result = await self._use_prepared_summary(ConversationId.model_validate(ctx.conversation_id), messages)
        if result is None:
            result = await self._write_summary_in_run(messages, window=window, instructions=request.focus)
        await ctx.emit(CompactionCompletedEvent(tokens=result.tokens_after, usage=result.usage))
        if not result.compacted:
            return None

        summary = convert_message_to_pydantic(result.history[0])
        part = summary.parts[-1]
        assert isinstance(part, CompactionPart)
        kept = request.messages[len(messages) + 1 - len(result.history) :]

        return PydanticCompactionResult(messages=[summary, *kept], part=part, handler='ovid_agent', kept_from=1)

    async def compact(self, messages: tuple[AgentMessage, ...], instructions: str | None) -> CompactionResult:
        summary = await self._summarizer.write_summary(messages, instructions=instructions)
        return build_compaction_result(messages, summary, self._settings.summary_augmenters)

    async def _use_prepared_summary(
        self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]
    ) -> CompactionResult | None:
        prepared = self._summarizer.prepared
        summary = None if prepared is None else await prepared.take_summary(conversation_id)
        if summary is None:
            return None
        if messages[: summary.cut] != summary.covered:
            logger.debug('Prepared context summary result: stale')
            return None

        result = build_compaction_result(messages, summary, self._settings.summary_augmenters)
        outcome = 'used' if result.tokens_after < result.tokens_before else 'larger'
        logger.debug('Prepared context summary result: %s', outcome)
        return result if outcome == 'used' else None

    async def _write_summary_in_run(
        self, messages: tuple[AgentMessage, ...], *, window: int, instructions: str | None
    ) -> CompactionResult:
        try:
            return await self.compact(messages, instructions)
        except OvidCoreError as error:
            if estimate_context_tokens(messages) > window:
                raise
            logger.warning('The context summary failed with %s, so the run keeps its history', type(error).__name__)
        return build_compaction_result(messages, None, ())

    async def _prepare_summary(self, messages: tuple[AgentMessage, ...]) -> PreparedSummary | None:
        try:
            summary = await self._summarizer.write_summary(messages, instructions=None)
        except OvidCoreError as error:
            logger.warning('The background context summary failed with %s', type(error).__name__)
            summary = None
        if summary is None:
            logger.debug('Prepared context summary result: failed')
        return summary


def resolve_window(context_window: int | None, model: AbstractModel) -> int:
    return context_window or resolve_context_window(model) or DEFAULT_CONTEXT_WINDOW
