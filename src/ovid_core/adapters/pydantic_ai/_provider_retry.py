from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NoReturn, cast

from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai._fallback import jittered_backoff
from pydantic_ai.capabilities import AbstractCapability, RetryOnModelErrors
from pydantic_ai.exceptions import ModelHTTPError, ModelOverloadedError, RetryModelRequest
from pydantic_ai.messages import AgentStreamEvent, ModelResponse
from pydantic_ai.models import ModelRequestContext

from ovid_core.adapters.pydantic_ai._events import OvidProviderRetry
from ovid_core.adapters.pydantic_ai._provider_errors import (
    classify_provider_failure,
    is_quota_error,
    starts_recovery_cycle,
)
from ovid_core.policy import ProviderFailureKind, ProviderRetryPolicy


class ProviderRetryRelay[Deps](AbstractCapability[Deps]):
    """Give each provider retry event to the run stream when a hook emits it.

    Pydantic AI yields an event that a hook emits during a model request only after the request ends. The retry
    waits and recovery cycles of one request can take minutes, and a run that stops during them loses the events.
    """

    def __init__(self, deliver: Callable[[OvidProviderRetry], None]) -> None:
        self.id = 'ovid_core.provider_retry_relay'
        self._deliver = deliver

    def listens_to(self, event: AgentStreamEvent) -> bool:
        return isinstance(event, OvidProviderRetry)

    async def on_event(self, ctx: PydanticRunContext[Deps], *, event: AgentStreamEvent) -> None:
        del ctx
        self._deliver(cast(OvidProviderRetry, event))


def get_recovery_delay[Deps](
    ctx: PydanticRunContext[Deps], delay: float, *, cycle: int, retry_after: float | None
) -> float:
    # A provider wait longer than 120 seconds is not obeyed, as in the Hermes agent cycles.
    if retry_after is not None and retry_after <= 120:
        return retry_after

    return jittered_backoff(ctx, 1, initial_delay=delay, max_delay=delay, key=f'cycle:{cycle}')


@dataclass(init=False)
class ProviderRetryEvents[Deps](RetryOnModelErrors[Deps]):
    """Emit a provider retry event before each wait of `RetryOnModelErrors`, and wait longer for an overload.

    The upstream capability computes the attempt and the delay in private members and waits in the private
    `_retry_later`. `for_run` copies the capability for each run, so the stored hook context belongs to one run.
    The compiler gives recovery delays only to an agent without a route, because on a route the error that ends
    the run comes from `_RouteFallback`, which runs after this capability.
    """

    overload_initial_delay: float
    recovery_delays: tuple[float, ...]
    _failure: tuple[PydanticRunContext[Deps], Exception | None] = field(repr=False)
    _cycle: int = field(repr=False)

    def __init__(self, policy: ProviderRetryPolicy, *, recovery_delays: tuple[float, ...]) -> None:
        super().__init__(
            max_attempts=policy.max_attempts,
            initial_delay=policy.initial_delay_seconds,
            max_delay=policy.max_delay_seconds,
        )
        self.overload_initial_delay = policy.overload_initial_delay_seconds
        self.recovery_delays = recovery_delays
        self._cycle = 0

    async def prepare_model_request(
        self,
        ctx: PydanticRunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        if ctx.run_step != self._step:
            self._cycle = 0
        return await super().prepare_model_request(ctx, request_context)

    async def on_model_request_error(
        self,
        ctx: PydanticRunContext[Deps],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        self._failure = (ctx, error)
        if is_quota_error(error) or classify_provider_failure(error) is ProviderFailureKind.AUTHENTICATION:
            raise error
        try:
            return await super().on_model_request_error(ctx, request_context=request_context, error=error)
        except RetryModelRequest:
            raise
        except Exception:
            cycle = self._cycle + 1
            if cycle > len(self.recovery_delays) or not starts_recovery_cycle(error):
                raise
        delay = get_recovery_delay(ctx, self.recovery_delays[cycle - 1], cycle=cycle, retry_after=error.retry_after)
        self._cycle = cycle
        # The next attempt then starts a new attempt count and a new request deadline.
        self._model = None
        await self._wait(delay, cycle=cycle)

    async def after_model_request(
        self,
        ctx: PydanticRunContext[Deps],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        self._failure = (ctx, None)
        return await super().after_model_request(ctx, request_context=request_context, response=response)

    def _delay(self, ctx: PydanticRunContext[Deps], retry_after: float | None) -> float | None:
        error = self._failure[1]
        overloaded = isinstance(error, ModelOverloadedError) or (
            isinstance(error, ModelHTTPError) and error.status_code == 529
        )
        if retry_after is None and overloaded:
            retry_after = min(self.overload_initial_delay * 2 ** (self._attempt - 1), self.max_delay)
        return super()._delay(ctx, retry_after)

    async def _retry_later(self, delay: float) -> NoReturn:
        await self._wait(delay, cycle=None)

    async def _wait(self, delay: float, *, cycle: int | None) -> NoReturn:
        ctx, error = self._failure
        failure_kind = 'rejected' if error is None else type(error).__name__
        await ctx.emit(
            OvidProviderRetry(attempt=self._attempt, delay_seconds=delay, failure_kind=failure_kind, cycle=cycle)
        )
        await super()._retry_later(delay)
