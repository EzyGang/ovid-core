from dataclasses import dataclass, replace

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CombinedCapability
from pydantic_ai.models import ModelRequestContext
from pydantic_ai_harness import WarnNearLimits, WrapUpAtLimits

from ovid_core.adapters.pydantic_ai._usage_tracking import USAGE_TRACKING_ID, UsageTrackingCapability
from ovid_core.capabilities.budget import RequestBudgetCapability


@dataclass
class _WrapUpAtRunLimits[Deps](WrapUpAtLimits[Deps]):
    """`WrapUpAtLimits` sees only the limits of the run policy, but the usage tracker of the run can stop it earlier."""

    async def before_model_request(
        self, ctx: RunContext[Deps], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        tracking = ctx.capabilities.get(USAGE_TRACKING_ID)
        tracked = tracking.get_request_limit() if isinstance(tracking, UsageTrackingCapability) else None
        limits = ctx.usage_limits
        if (
            tracked is not None
            and limits is not None
            and (limits.request_limit is None or tracked < limits.request_limit)
        ):
            ctx = replace(ctx, usage_limits=replace(limits, request_limit=tracked))

        return await super().before_model_request(ctx, request_context)


def adapt_request_budget_capability[Deps](source: RequestBudgetCapability[Deps]) -> AbstractCapability[Deps]:
    # The wrap-up reads the request limit of the run. WarnNearLimits gets the limit from the capability.
    return CombinedCapability[Deps](
        capabilities=(
            _WrapUpAtRunLimits[Deps](prompt=source.wrap_up_prompt),
            WarnNearLimits[Deps](max_iterations=source.requests, warning_threshold=source.warning_threshold),
        ),
        id=source.id,
        description=source.description,
    )
