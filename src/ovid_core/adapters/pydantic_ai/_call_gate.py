from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.capabilities import ValidatedToolArgs
from pydantic_ai.exceptions import ApprovalRequired, SkipToolExecution
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.tools import ToolDefinition, ToolDenied

from ovid_core.adapters.pydantic_ai._deferred_tools import ANSWERED_REQUEST_KEY, CALL_ARGUMENTS_KEY, HOOK_APPROVAL_KEY
from ovid_core.adapters.pydantic_ai._tool_context import allowed_call
from ovid_core.adapters.pydantic_ai.effects import get_declared_access
from ovid_core.hooks.models import Deny, RequireApproval, ToolCall
from ovid_core.permissions.policy import PermissionPolicy, PermissionRequest
from ovid_core.permissions.sessions import answering_conversation
from ovid_core.tools.access import CallAccess
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolApproval


@dataclass(frozen=True, slots=True)
class CallGate[Deps]:
    """Hold a call until nobody has a question about it.

    An approval counts only for the arguments that the user saw. When a hook changed them after that, the call asks
    again, or the policy denies it in a run without a user. A hook changes a call with a new `ToolCall`, so each call
    that is not the `original` object has changed arguments.
    """

    policy: PermissionPolicy | None
    context: ToolExecutionContext[Deps]
    tool: BaseTool[Deps, Any, Any] | None
    tool_def: ToolDefinition
    original: ToolCall
    model_arguments: dict[str, Any]
    answered_arguments: dict[str, Any]

    @classmethod
    def create(
        cls,
        ctx: PydanticRunContext[Deps],
        call: ToolCallPart,
        *,
        policy: PermissionPolicy | None,
        context: ToolExecutionContext[Deps],
        tool: BaseTool[Deps, Any, Any] | None,
        tool_def: ToolDefinition,
        original: ToolCall,
    ) -> CallGate[Deps]:
        arguments = call.args_as_dict()
        metadata = ctx.tool_call_metadata if isinstance(ctx.tool_call_metadata, dict) else {}
        # A Pydantic AI capability gives no request with its approval. It approves the call as the model sent it.
        answered = metadata.get(ANSWERED_REQUEST_KEY, {}).get('arguments', arguments)
        return cls(policy, context, tool, tool_def, original, arguments, answered)

    async def check(self, call: ToolCall, *, question: RequireApproval | None = None) -> bool:
        """Raise a denial or a question, or return whether the policy answered a question of the tool.

        A `question` is new, so an approval that the call already has does not answer it.
        """
        arguments = self.model_arguments if call is self.original else call.arguments
        is_approved = self.context.approved and question is None and arguments == self.answered_arguments
        if self.context.approved and question is None and not is_approved:
            question = RequireApproval(reason='The arguments changed after the approval')

        access = CallAccess()
        decision: Deny | RequireApproval | None = question
        if self.policy is not None:
            access, decision = await self._ask_policy(self.policy, call, question, is_approved=is_approved)

        if isinstance(decision, Deny):
            raise SkipToolExecution(ToolDenied(decision.message))
        if decision is not None:
            approval = ToolApproval(required=True, reason=decision.reason, metadata=decision.metadata)
            raise ApprovalRequired(
                {HOOK_APPROVAL_KEY: approval.model_dump(mode='json'), **self._describe_changed_arguments(call)}
            )
        return any(resource.asks for resource in access.resources)

    async def start_tool[Result](
        self,
        call: ToolCall,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
        *,
        is_answered: bool,
    ) -> Result:
        """Start the tool. When it raises a question that the policy answers, start it again as an approved call."""
        try:
            return await _run_allowed(call.tool_call_id if is_answered else None, handler, args)
        except ApprovalRequired as error:
            metadata = error.metadata or {}
            try:
                await self.check(call, question=RequireApproval(metadata=metadata))
            except ApprovalRequired:
                # The request keeps the form that the tool gave it.
                raise ApprovalRequired({**metadata, **self._describe_changed_arguments(call)}) from error
        return await _run_allowed(call.tool_call_id, handler, args)

    def _describe_changed_arguments(self, call: ToolCall) -> dict[str, Any]:
        return {} if call is self.original else {CALL_ARGUMENTS_KEY: call.arguments}

    async def _ask_policy(
        self, policy: PermissionPolicy, call: ToolCall, question: RequireApproval | None, *, is_approved: bool
    ) -> tuple[CallAccess, Deny | RequireApproval | None]:
        try:
            access = await self._describe_access(call)
            decision = await policy.check(
                PermissionRequest(
                    call=call,
                    access=access,
                    conversation_id=answering_conversation.get() or self.context.run.conversation_id,
                    approval=ToolApproval.model_validate((self.tool_def.metadata or {}).get('ovid_approval', {})),
                    question=question,
                    is_approved=is_approved,
                )
            )
        except Exception as error:
            raise SkipToolExecution(ToolDenied('Tool call denied: the permission check failed.')) from error
        return access, decision

    async def _describe_access(self, call: ToolCall) -> CallAccess:
        if self.tool is not None:
            return await self.tool.describe_access(self.context, self.tool.args_type.model_validate(call.arguments))
        # An MCP server supplies the definition of its tool, so nothing in it can declare the access.
        return CallAccess() if call.source == 'mcp' else get_declared_access(self.tool_def)


async def _run_allowed[Result](
    tool_call_id: str | None, handler: Callable[[ValidatedToolArgs], Awaitable[Result]], args: ValidatedToolArgs
) -> Result:
    """Show the tool an approved call when `tool_call_id` names it."""
    token = allowed_call.set(tool_call_id)
    try:
        return await handler(args)
    finally:
        allowed_call.reset(token)
