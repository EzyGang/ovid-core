from ovid_core.child_runs.models import ChildApproval, ChildPendingCall, ChildRunStore
from ovid_core.errors import ToolApprovalRequired
from ovid_core.messages.models import pending_tool_calls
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


async def stored_answers(
    store: ChildRunStore,
    conversation_id: ConversationId,
    *,
    approved: bool,
) -> DeferredToolResume | None:
    record = await store.load_deferred_requests(conversation_id)
    pending = {call.tool_call_id for call in pending_tool_calls(await store.load(conversation_id))}
    calls = tuple(call for call in record.calls if call.tool_call_id in pending) if record is not None else ()
    if not calls:
        return None

    return answered(DeferredToolRequests(calls=calls), approved=approved)


def answered(requests: DeferredToolRequests, *, approved: bool) -> DeferredToolResume:
    return requests.resume({call.tool_call_id: _answer(call, approved=approved) for call in requests.calls})


def _answer(call: DeferredToolRequest, *, approved: bool) -> DeferredToolAnswer:
    if call.kind != 'approval':
        return ToolCallFailed(message='A child run cannot wait for this call.')
    if approved:
        return ToolCallApproved()

    return ToolCallDenied(message='The parent run continued with a new prompt.')


def approval_required(
    requests: DeferredToolRequests, *, conversation_id: ConversationId, profile: str
) -> ToolApprovalRequired:
    calls = tuple(
        ChildPendingCall(
            tool_name=call.tool_name,
            arguments=call.arguments,
            reason=call.approval.reason if call.approval is not None else None,
        )
        for call in requests.calls
    )
    names = ', '.join(call.tool_name for call in calls)
    approval = ChildApproval(
        child_conversation_id=conversation_id,
        summary=f'Child run {profile!r} asks to run: {names}',
        calls=calls,
    )

    return ToolApprovalRequired(metadata={'child_run': approval.model_dump(mode='json')})
