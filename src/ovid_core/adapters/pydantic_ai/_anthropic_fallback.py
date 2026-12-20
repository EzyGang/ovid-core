from collections.abc import Iterator, Sequence
from dataclasses import replace

from anthropic.types.beta import BetaFallbackBlock, BetaMessage, BetaRawContentBlockStartEvent
from pydantic_ai.messages import ModelResponse, ModelResponseStreamEvent, ThinkingPart, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings, AnthropicStreamedResponse
from pydantic_ai.models.anthropic._streaming import AnthropicEventStream
from pydantic_ai.models.anthropic._threads import ThreadRecord


class FallbackBoundaryAnthropicModel(AnthropicModel):
    """Keep the boundary of a server-side fallback, where a `fallback` block marks a model switch in one response.

    Anthropic rejects a replayed turn with thinking or client tool calls from before the final `fallback` block.
    Pydantic AI drops the block (pydantic-ai#12149), so this class records it. Remove it after an upstream fix.
    """

    def _process_response(
        self,
        response: BetaMessage,
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        history_fetched_pages: Sequence[tuple[str, str]] = (),
        *,
        code_execution_in_open_turn: bool = False,
    ) -> ModelResponse:
        fallbacks = [block for block in response.content if isinstance(block, BetaFallbackBlock)]
        content = [block for block in response.content if not isinstance(block, BetaFallbackBlock)]

        mapped = super()._process_response(
            response.model_copy(update={'content': content}),
            model_request_parameters,
            model_settings,
            history_fetched_pages,
            code_execution_in_open_turn=code_execution_in_open_turn,
        )

        return _stamp_fallback(mapped, fallbacks[-1]) if fallbacks else mapped

    async def _process_streamed_response(
        self,
        response: AnthropicEventStream,
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        history_fetched_pages: Sequence[tuple[str, str]] = (),
        *,
        code_execution_in_open_turn: bool = False,
        thread_record: ThreadRecord | None = None,
    ) -> AnthropicStreamedResponse:
        streamed = await super()._process_streamed_response(
            response,
            model_request_parameters,
            model_settings,
            history_fetched_pages,
            code_execution_in_open_turn=code_execution_in_open_turn,
            thread_record=thread_record,
        )
        # Pydantic AI builds the stream object here with many private fields, so the class changes in place.
        streamed.__class__ = _FallbackBoundaryStreamedResponse

        return streamed


class _FallbackBoundaryStreamedResponse(AnthropicStreamedResponse):
    _fallback: BetaFallbackBlock | None = None
    _fallback_boundary: int = 0

    def get(self) -> ModelResponse:
        response = super().get()
        fallback = self._fallback
        if fallback is None:
            return response

        parts = [
            part
            for index, part in enumerate(response.parts)
            if index >= self._fallback_boundary or not isinstance(part, ThinkingPart | ToolCallPart)
        ]

        return _stamp_fallback(replace(response, parts=parts), fallback)

    def _map_content_block_start(self, event: BetaRawContentBlockStartEvent) -> Iterator[ModelResponseStreamEvent]:
        if isinstance(event.content_block, BetaFallbackBlock):
            self._fallback = event.content_block
            self._fallback_boundary = len(self._parts_manager.get_parts())

        return super()._map_content_block_start(event)


def _stamp_fallback(response: ModelResponse, fallback: BetaFallbackBlock) -> ModelResponse:
    details = fallback.model_dump(mode='json', by_alias=True, exclude={'type'}, exclude_none=True)

    return replace(
        response,
        model_name=fallback.to.model,
        provider_details={**(response.provider_details or {}), 'fallback': details},
    )
