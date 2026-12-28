from collections.abc import Sequence
from typing import cast

from pydantic_ai import RunContext
from pydantic_ai.capabilities import ModelFallback
from pydantic_ai.models import Model, ModelRequestContext
from pydantic_ai.models.fallback import FallbackModel

from ovid_core.adapters.pydantic_ai._events import OvidProviderRetry
from ovid_core.adapters.pydantic_ai._provider_errors import should_fallback, starts_recovery_cycle
from ovid_core.adapters.pydantic_ai._provider_retry import get_recovery_delay
from ovid_core.adapters.pydantic_ai.models import _resolve_model
from ovid_core.errors import ModelResolutionError
from ovid_core.routing.models import ModelCapabilities, ModelHandle


class _Route(FallbackModel):
    def __init__(self, models: Sequence[Model]) -> None:
        super().__init__(models[0], *models[1:], fallback_on=should_fallback)


class _RouteFallback[Deps](ModelFallback[Deps]):
    """Attempt the later candidates of a route inside the agent run, so that provider retries see each candidate.

    Each recovery cycle is a further upstream pass through the route. The error that ends a route run comes from
    this capability, so the cycles must start here and not in `ProviderRetryEvents`. The first attempt of a pass
    also starts a new attempt count in `RetryOnModelErrors`.
    """

    def __init__(self, handle: ModelHandle, route: _Route, *, recovery_delays: tuple[float, ...]) -> None:
        super().__init__(*route.models[1:], fallback_on=should_fallback, passes=len(recovery_delays) + 1)
        self._handle = handle
        self._resolved_step: int | None = None
        self._recovery_delays = recovery_delays
        self._pass_attempts = 0

    async def prepare_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        if self._handle.resolve is not None and ctx.run_step != self._resolved_step:
            self._resolved_step = ctx.run_step
            self.models = list(cast(_Route, await _resolve_model(self._handle)).models[1:])
        if ctx.run_step != self._step:
            self._pass_attempts = 0
        elif self._pass_wait is not None:
            failure = next(error for error in reversed(self._chain.exceptions) if starts_recovery_cycle(error))
            await ctx.emit(
                OvidProviderRetry(
                    attempt=self._pass_attempts,
                    delay_seconds=self._pass_wait,
                    failure_kind=type(failure).__name__,
                    cycle=self._pass - 1,
                )
            )
            self._pass_attempts = 0
        request_context = await super().prepare_model_request(ctx, request_context)
        self._pass_attempts += 1

        return request_context

    def _waiting_may_help(self) -> bool:
        return any(starts_recovery_cycle(error) for error in self._chain.exceptions[self._pass_errors :])

    def _pass_delay(self, ctx: RunContext[Deps]) -> float | None:
        retry_afters = [
            error.retry_after
            for error in self._chain.exceptions[self._pass_errors :]
            if starts_recovery_cycle(error) and error.retry_after is not None
        ]
        return get_recovery_delay(
            ctx, self._recovery_delays[self._pass - 1], cycle=self._pass, retry_after=min(retry_afters, default=None)
        )


def _get_route_primary(model: Model) -> Model:
    return model.models[0] if isinstance(model, _Route) else model


def compile_fallback_model(*, model_id: str, handles: Sequence[ModelHandle]) -> ModelHandle:
    if len(handles) == 1:
        return handles[0]
    handles = tuple(handles)
    native_models = [cast(Model, handle.runtime) for handle in handles]
    if not all(isinstance(model, Model) for model in native_models):
        raise ModelResolutionError('Resolved model is not compatible with the Pydantic AI adapter')
    runtime = _Route(native_models)
    context_window = None
    if all(handle.context_window is not None for handle in handles):
        context_window = min(cast(int, handle.context_window) for handle in handles)

    async def resolve() -> Model:
        nonlocal native_models, runtime
        current_models = [await _resolve_model(handle) for handle in handles]
        if any(current is not previous for current, previous in zip(current_models, native_models, strict=True)):
            runtime = _Route(current_models)
            native_models = current_models
        return runtime

    return ModelHandle(
        model_id=model_id,
        model_name=runtime.model_name,
        capabilities=_get_shared_capabilities(handles),
        runtime=runtime,
        context_window=context_window,
        resolve=resolve if any(handle.resolve is not None for handle in handles) else None,
    )


def _get_shared_capabilities(handles: Sequence[ModelHandle]) -> ModelCapabilities:
    prompt_caches = {handle.capabilities.prompt_cache for handle in handles}
    compactions = {handle.capabilities.native_compaction for handle in handles}

    return ModelCapabilities(
        tools=all(handle.capabilities.tools for handle in handles),
        json_schema_output=all(handle.capabilities.json_schema_output for handle in handles),
        json_object_output=all(handle.capabilities.json_object_output for handle in handles),
        image_output=all(handle.capabilities.image_output for handle in handles),
        thinking=all(handle.capabilities.thinking for handle in handles),
        input_token_counting=all(handle.capabilities.input_token_counting for handle in handles),
        native_web_search=all(handle.capabilities.native_web_search for handle in handles),
        native_web_fetch=all(handle.capabilities.native_web_fetch for handle in handles),
        image_input=all(handle.capabilities.image_input for handle in handles),
        prompt_cache=prompt_caches.pop() if len(prompt_caches) == 1 else None,
        native_compaction=compactions.pop() if len(compactions) == 1 else None,
    )
