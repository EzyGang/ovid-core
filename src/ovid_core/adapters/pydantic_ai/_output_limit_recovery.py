from itertools import takewhile
from typing import Any

from pydantic_ai import CallToolsNode, ModelRequestNode, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentNode, NodeResult
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, RetryFeedbackPart, RetryInfo, ThinkingPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.settings import ModelSettings, ThinkingLevel

from ovid_core.adapters.pydantic_ai._events import OvidOutputLimitRecovery


_FOLLOW_UP = (
    'Your last response reached the output token limit before it gave an answer or a tool call. '
    'Act now: make the next tool call or give the answer. Split the remaining work into smaller steps.'
)
_LOWER_EFFORT: dict[ThinkingLevel, ThinkingLevel] = {'max': 'xhigh', 'xhigh': 'high', 'high': 'medium', 'medium': 'low'}


class OutputLimitRecoveryCapability[Deps](AbstractCapability[Deps]):
    """Ask the model once to act in smaller steps after a response that reached the output token limit with only
    thinking.

    The stopped response stays in history, so the stored conversation keeps it. No request sends it to the provider
    again, because its thinking can lack the signature that a provider needs to accept it.
    """

    async def after_node_run(
        self,
        ctx: RunContext[Deps],
        *,
        node: AgentNode[Deps],
        result: NodeResult[Deps],
    ) -> NodeResult[Deps]:
        del ctx
        if not (isinstance(node, ModelRequestNode) and isinstance(result, CallToolsNode)):
            return result
        if not _is_cut_off(result.model_response) or _has_follow_up(node.request):
            return result

        follow_up = RetryFeedbackPart(_FOLLOW_UP, retry=RetryInfo(cause='model_retry'))

        return ModelRequestNode[Deps, Any](ModelRequest(parts=[follow_up]))

    async def before_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        step = takewhile(lambda message: isinstance(message, ModelRequest), reversed(request_context.messages))
        if not any(_has_follow_up(message) for message in step):
            return request_context

        settings = request_context.model_settings or ModelSettings()
        if 'thinking' in settings:
            settings['thinking'] = _LOWER_EFFORT.get(settings['thinking'], settings['thinking'])
        request_context.model_settings = settings
        await ctx.emit(OvidOutputLimitRecovery(finish_reason='length', effort=settings.get('thinking')))

        return request_context

    async def prepare_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Leave the stopped responses out here, because a `before_model_request` hook of another capability can write
        its request messages back to the history.
        """
        del ctx
        request_context.messages = [message for message in request_context.messages if not _is_cut_off(message)]

        return request_context


def _is_cut_off(message: ModelMessage) -> bool:
    return (
        isinstance(message, ModelResponse)
        and message.finish_reason == 'length'
        and all(isinstance(part, ThinkingPart) for part in message.parts)
    )


def _has_follow_up(message: ModelMessage) -> bool:
    return any(isinstance(part, RetryFeedbackPart) and part.content == _FOLLOW_UP for part in message.parts)
