from dataclasses import dataclass, field
from typing import NoReturn

from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.capabilities import RetryOnModelErrors
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import ModelRequestContext

from ovid_core.adapters.pydantic_ai._events import OvidProviderRetry


@dataclass(init=False)
class ProviderRetryEvents[Deps](RetryOnModelErrors[Deps]):
    """Emit a provider retry event before each wait of `RetryOnModelErrors`.

    The upstream capability computes the attempt and the delay in private members and waits in the private
    `_retry_later`. `for_run` copies the capability for each run, so the stored hook context belongs to one run.
    """

    _failure: tuple[PydanticRunContext[Deps], str] = field(repr=False)

    async def on_model_request_error(
        self,
        ctx: PydanticRunContext[Deps],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        self._failure = (ctx, type(error).__name__)
        return await super().on_model_request_error(ctx, request_context=request_context, error=error)

    async def after_model_request(
        self,
        ctx: PydanticRunContext[Deps],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        self._failure = (ctx, 'rejected')
        return await super().after_model_request(ctx, request_context=request_context, response=response)

    async def _retry_later(self, delay: float) -> NoReturn:
        ctx, failure_kind = self._failure
        await ctx.emit(OvidProviderRetry(attempt=self._attempt, delay_seconds=delay, failure_kind=failure_kind))
        await super()._retry_later(delay)
