from collections.abc import Mapping
from datetime import UTC, datetime

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, HandleDeferredToolCalls
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.messages import INTERRUPTED_TOOL_RETURN_CONTENT
from pydantic_ai.tools import DeferredToolRequests as PydanticDeferredToolRequests
from pydantic_ai.tools import DeferredToolResults, ToolApproved, ToolDenied

from ovid_core.capabilities.deferred import DeferredToolAnswerCapability
from ovid_core.messages.models import AgentMessage, ToolReturnPart, find_pending_tool_calls
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.tools.deferred import (
    DeferredToolAnswer,
    DeferredToolRequest,
    DeferredToolRequests,
    ToolCallApproved,
    ToolCallDenied,
    ToolCallReturned,
)
from ovid_core.tools.models import ToolApproval


# The metadata keys of the Pydantic AI requests and results. No key reaches an `ovid_core` value.
HOOK_APPROVAL_KEY = 'ovid_hook_approval'
CALL_ARGUMENTS_KEY = 'ovid_call_arguments'
ANSWERED_REQUEST_KEY = 'ovid_answered_request'


def build_interrupted_closing(
    messages: tuple[AgentMessage, ...], conversation_id: ConversationId
) -> AgentMessage | None:
    """Return the request that closes the pending calls of the history as interrupted before a new prompt.

    The request has no run ID because Pydantic AI rejects a history that contains the ID of the current run.
    """
    pending = find_pending_tool_calls(messages)
    if not pending:
        return None

    return AgentMessage(
        role='request',
        parts=tuple(
            ToolReturnPart(
                tool_name=call.tool_name,
                content=INTERRUPTED_TOOL_RETURN_CONTENT,
                tool_call_id=call.tool_call_id,
                outcome='interrupted',
            )
            for call in pending
        ),
        conversation_id=conversation_id,
        timestamp=datetime.now(UTC),
    )


class StaticApprovalRecorder[Deps](AbstractCapability[Deps]):
    """Record the Ovid approval of each call that waits because its tool definition requires approval."""

    def __init__(self) -> None:
        self.id = 'ovid_core.static_approvals'
        self.approvals: dict[str, ToolApproval] = {}

    async def handle_deferred_tool_calls(
        self,
        ctx: RunContext[Deps],
        *,
        requests: PydanticDeferredToolRequests,
    ) -> DeferredToolResults | None:
        self.approvals.update(get_static_approvals(ctx, requests))

        return None


def get_static_approvals[Deps](
    ctx: RunContext[Deps], requests: PydanticDeferredToolRequests
) -> dict[str, ToolApproval]:
    """Return the Ovid approval of each call that waits because its tool definition requires approval."""
    approvals: dict[str, ToolApproval] = {}
    for call in requests.approvals:
        tool_def = ctx.tool_manager.get_tool_def(call.tool_name) if ctx.tool_manager is not None else None
        metadata = tool_def.metadata if tool_def is not None and tool_def.kind == 'unapproved' else None
        if metadata is not None and 'ovid_approval' in metadata:
            approvals[call.tool_call_id] = ToolApproval.model_validate(metadata['ovid_approval'])

    return approvals


def adapt_deferred_answer_capability[Deps](source: DeferredToolAnswerCapability[Deps]) -> HandleDeferredToolCalls[Deps]:
    async def answer(ctx: RunContext[Deps], requests: PydanticDeferredToolRequests) -> DeferredToolResults:
        pending = convert_deferred_requests_from_pydantic(requests, get_static_approvals(ctx, requests))
        answers = await source.answerer(
            pending,
            conversation_id=ConversationId.model_validate(ctx.conversation_id),
            run_id=RunId.model_validate(ctx.run_id),
        )
        pending.check_answers(answers)

        return convert_deferred_results_to_pydantic(pending, answers)

    return HandleDeferredToolCalls[Deps](
        handler=answer,
        id=source.id,
        description=source.description,
        defer_loading=source.defer_loading,
    )


def convert_deferred_requests_from_pydantic(
    requests: PydanticDeferredToolRequests,
    approvals: Mapping[str, ToolApproval],
) -> DeferredToolRequests:
    calls: list[DeferredToolRequest] = []
    for call in (*requests.approvals, *requests.calls):
        metadata = dict(requests.metadata.get(call.tool_call_id) or {})
        arguments = metadata.pop(CALL_ARGUMENTS_KEY, None)
        approval = approvals.get(call.tool_call_id)
        if HOOK_APPROVAL_KEY in metadata:
            approval = ToolApproval.model_validate(metadata[HOOK_APPROVAL_KEY])
            metadata = approval.metadata
        calls.append(
            DeferredToolRequest(
                tool_call_id=call.tool_call_id,
                tool_name=call.tool_name,
                arguments=call.args_as_dict() if arguments is None else arguments,
                kind=requests.kind(call.tool_call_id),
                approval=approval,
                metadata=metadata or None,
            )
        )

    return DeferredToolRequests(calls=tuple(calls))


def convert_deferred_results_to_pydantic(
    requests: DeferredToolRequests, answers: Mapping[str, DeferredToolAnswer]
) -> DeferredToolResults:
    """Convert the answers. An approval carries the request that the user saw, so it cannot approve another call."""
    results = DeferredToolResults()
    calls = {call.tool_call_id: call for call in requests.calls}
    for call_id, answer in answers.items():
        if isinstance(answer, ToolCallApproved):
            results.approvals[call_id] = ToolApproved()
            request = calls[call_id].model_dump(mode='json', include={'arguments', 'metadata'})
            results.metadata[call_id] = {ANSWERED_REQUEST_KEY: request}
        elif isinstance(answer, ToolCallDenied):
            results.approvals[call_id] = ToolDenied(answer.message)
        elif isinstance(answer, ToolCallReturned):
            results.calls[call_id] = answer.value
        else:
            results.calls[call_id] = ToolFailed(answer.message)

    return results
