from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, WrapRunHandler
from pydantic_ai.capabilities.abstract import AgentNode, NodeResult, ValidatedToolArgs
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import UsageLimits

from ovid_core.adapters.pydantic_ai._events import OvidUsageUpdate
from ovid_core.adapters.pydantic_ai.usage import (
    convert_aggregate_usage_from_pydantic,
    convert_request_usage_from_pydantic,
)
from ovid_core.policy import AgentRunPolicy
from ovid_core.usage.models import Usage
from ovid_core.usage.tracking import UsageTracker


USAGE_TRACKING_ID = 'ovid_core.usage_tracking'


class UsageTrackingCapability[Deps](AbstractCapability[Deps]):
    """Keep the usage of one run, and add each increase to the tracker."""

    def __init__(self, *, tracker: UsageTracker | None) -> None:
        self.id = USAGE_TRACKING_ID
        self._tracker = tracker
        self._recorded = Usage()
        self._responses = Usage()

    @property
    def usage(self) -> Usage:
        return self._recorded

    async def record(self, current: Usage) -> None:
        delta = current.compute_delta_since(self._recorded)
        self._recorded = current
        if self._tracker is not None:
            await self._tracker.add(delta)

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost')

    def get_request_limit(self) -> int | None:
        """Return the request limit of the tracker for this run, without the requests of the other tracked runs."""
        limits = None if self._tracker is None else self._tracker.limits
        if self._tracker is None or limits is None or limits.requests is None:
            return None

        others = self._tracker.aggregate_usage.request_count - self._recorded.request_count
        return limits.requests - others

    async def before_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        del ctx
        if self._tracker is not None:
            self._tracker.check_before_request()

        return request_context

    async def after_node_run(
        self,
        ctx: RunContext[Deps],
        *,
        node: AgentNode[Deps],
        result: NodeResult[Deps],
    ) -> NodeResult[Deps]:
        del node
        requests = self._recorded.request_count
        usage = convert_aggregate_usage_from_pydantic(ctx.usage)
        await self.record(usage)
        if usage.request_count > requests:
            await self._emit_update(ctx, usage)

        return result

    async def _emit_update(self, ctx: RunContext[Deps], usage: Usage) -> None:
        response = next(message for message in reversed(ctx.messages) if isinstance(message, ModelResponse))
        request_usage = convert_request_usage_from_pydantic(
            response.usage,
            provider_namespace=response.provider_name or 'pydantic_ai',
            model_name=response.model_name,
        )
        # The upstream run total has no provider details and no model names.
        self._responses += Usage.from_requests((request_usage,))
        total = usage.model_copy(
            update={'provider_details': self._responses.provider_details, 'models': self._responses.models}
        )
        await ctx.emit(OvidUsageUpdate(usage=total, request_usage=request_usage))

    async def before_tool_execute(
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        del ctx, call, tool_def
        if self._tracker is not None:
            self._tracker.check_before_tool_call()

        return args

    async def wrap_run(
        self,
        ctx: RunContext[Deps],
        *,
        handler: WrapRunHandler,
    ) -> AgentRunResult[Any]:
        try:
            return await handler()
        finally:
            await self.record(convert_aggregate_usage_from_pydantic(ctx.usage))


def build_usage_limits(policy: AgentRunPolicy) -> UsageLimits:
    limits = policy.limits

    return UsageLimits(
        request_limit=limits.requests,
        tool_calls_limit=limits.tool_calls,
        input_tokens_limit=limits.input_tokens,
        output_tokens_limit=limits.output_tokens,
        total_tokens_limit=limits.total_tokens,
        per_request_input_tokens_limit=limits.per_request_input_tokens,
        count_tokens_before_request=limits.count_tokens_before_request,
    )
