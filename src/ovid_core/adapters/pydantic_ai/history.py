from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.models import ModelRequestContext

from ovid_core.adapters.pydantic_ai._tool_context import run_context_from_pydantic
from ovid_core.adapters.pydantic_ai.messages import message_from_pydantic, messages_to_pydantic
from ovid_core.capabilities.history import HistoryProcessorCapability


class HistoryProcessorAdapter[Deps](AbstractCapability[Deps]):
    def __init__(self, source: HistoryProcessorCapability[Deps]) -> None:
        self.id = source.id
        self.description = source.description
        self.defer_loading = source.defer_loading
        self._processor = source.processor

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='innermost')

    async def before_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        history = tuple(message_from_pydantic(message) for message in request_context.messages)
        processed = await self._processor(run_context_from_pydantic(ctx), history)
        messages = list(messages_to_pydantic(processed))
        request_context.messages = messages.copy()
        ctx.messages[:] = messages

        return request_context
