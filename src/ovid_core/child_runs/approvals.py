from pydantic import JsonValue

from ovid_core.child_runs.models import ChildApproval, ChildPendingCall, ChildRunStore
from ovid_core.errors import ToolApprovalRequired
from ovid_core.messages.models import find_pending_tool_calls
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.deferred import (
    DeferredToolAnswer,
    DeferredToolRequest,
    DeferredToolRequests,
    DeferredToolResume,
    ToolCallApproved,
    ToolCallDenied,
    ToolCallFailed,
)


_PARENT_DENIAL = 'The parent run continued with a new prompt.'


async def load_pending_requests(store: ChildRunStore, conversation_id: ConversationId) -> DeferredToolRequests | None:
    record = await store.load_deferred_requests(conversation_id)
    pending = {call.tool_call_id for call in find_pending_tool_calls(await store.load(conversation_id))}
    calls = tuple(call for call in record.calls if call.tool_call_id in pending) if record is not None else ()

    return DeferredToolRequests(calls=calls) if calls else None


def has_shown_calls(requests: DeferredToolRequests, approval_metadata: JsonValue) -> bool:
    """Tell whether the approved `task` call showed exactly these calls of its child run to the user."""
    match approval_metadata:
        case {'child_run': {'calls': shown}}:
            return shown == [call.model_dump(mode='json') for call in _build_pending_calls(requests)]
        case _:
            return False


def answer_requests(
    requests: DeferredToolRequests, *, approved: bool, denial: str = _PARENT_DENIAL
) -> DeferredToolResume:
    return requests.resume(
        {call.tool_call_id: _answer(call, approved=approved, denial=denial) for call in requests.calls}
    )


def _answer(call: DeferredToolRequest, *, approved: bool, denial: str) -> DeferredToolAnswer:
    if call.kind != 'approval':
        return ToolCallFailed(message='A child run cannot wait for this call.')
    if approved:
        return ToolCallApproved()

    return ToolCallDenied(message=denial)


def build_child_approval(
    requests: DeferredToolRequests, *, conversation_id: ConversationId, profile: str
) -> ChildApproval:
    calls = _build_pending_calls(requests)
    names = ', '.join(call.tool_name for call in calls)

    return ChildApproval(
        child_conversation_id=conversation_id,
        summary=f'Child run {profile!r} asks to run: {names}',
        calls=calls,
    )


def _build_pending_calls(requests: DeferredToolRequests) -> tuple[ChildPendingCall, ...]:
    return tuple(
        ChildPendingCall(
            tool_name=call.tool_name,
            arguments=call.arguments,
            reason=call.approval.reason if call.approval is not None else None,
            metadata=call.metadata,
        )
        for call in requests.calls
    )


def build_approval_required(
    requests: DeferredToolRequests, *, conversation_id: ConversationId, profile: str
) -> ToolApprovalRequired:
    approval = build_child_approval(requests, conversation_id=conversation_id, profile=profile)

    return ToolApprovalRequired(metadata={'child_run': approval.model_dump(mode='json')})
