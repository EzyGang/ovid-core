from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from pydantic import ValidationError
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry, SkipToolExecution, ToolFailed
from pydantic_ai.exceptions import ToolRetryError as PydanticToolRetryError
from pydantic_ai.messages import ToolCallPart, ToolReturn
from pydantic_ai.tools import ToolDefinition, ToolDenied
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_core import to_json, to_jsonable_python

from ovid_core.adapters.pydantic_ai._call_gate import CallGate
from ovid_core.adapters.pydantic_ai._events import PydanticAIToolEvents
from ovid_core.adapters.pydantic_ai._tool_context import build_tool_context_from_pydantic
from ovid_core.adapters.pydantic_ai._tool_execution import (
    convert_tool_result_from_pydantic,
    convert_tool_result_to_pydantic,
    format_invalid_arguments_message,
)
from ovid_core.adapters.pydantic_ai.effects import resolve_effect
from ovid_core.adapters.pydantic_ai.tools import PydanticAIToolsetAdapter
from ovid_core.capabilities.base import BaseCapability
from ovid_core.errors import ToolExecutionError, ToolValidationError
from ovid_core.hooks.base import BaseToolHook
from ovid_core.hooks.models import Deny, Proceed, RequireApproval, ToolCall
from ovid_core.permissions.policy import PermissionPolicy
from ovid_core.policy import AgentRetryPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.tools.base import BaseTool, ToolExecutionContext


_RETRY_SIGNALS = (PydanticToolRetryError, ModelRetry, ValidationError, ToolValidationError)


class OvidToolHooksCapability[Deps](AbstractCapability[Deps]):
    """Run Ovid tool hooks around the execution of every tool: Ovid, MCP, and upstream tools.

    Agent hooks apply to every tool. Capability hooks apply only to the tools that the capability owns.
    The agent hooks of a deferred capability apply only after the model loaded it, the same as its tools.
    With `permissions`, the policy decides about each call after its hooks, so no hook can change an approved call.
    """

    def __init__(
        self,
        *,
        hooks: tuple[BaseToolHook[Deps], ...],
        capabilities: Sequence[BaseCapability[Deps]],
        retries: AgentRetryPolicy,
        redactor: SecretRedactor,
        permissions: PermissionPolicy | None = None,
    ) -> None:
        self.id = 'ovid_core.tool_hooks'
        self._hooks = hooks
        self._agent_hooks = tuple(
            (capability.id if capability.defer_loading else None, capability.contributions.agent_hooks)
            for capability in capabilities
            if capability.contributions.agent_hooks
        )
        self._capability_hooks: dict[str | None, tuple[BaseToolHook[Deps], ...]] = {
            capability.id: capability.contributions.hooks for capability in capabilities
        }
        self._retries = retries
        self._redactor = redactor
        self._permissions = permissions

    async def wrap_tool_execute[Result](
        self,
        ctx: PydanticRunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
    ) -> Result | ToolReturn[Any]:
        metadata = tool_def.metadata or {}
        owner = metadata.get('ovid_capability_id', tool_def.capability_id)
        capability_id = owner if isinstance(owner, str) else None
        agent_hooks = (
            hook
            for deferred_id, capability_hooks in self._agent_hooks
            if deferred_id is None or deferred_id in ctx.loaded_capability_ids
            for hook in capability_hooks
        )
        hooks = (*self._hooks, *agent_hooks, *self._capability_hooks.get(capability_id, ()))
        if not hooks and self._permissions is None:
            return await handler(args)
        hooked = _HookedCall.start(
            ctx,
            call=call,
            tool_def=tool_def,
            args=args,
            hooks=hooks,
            capability_id=capability_id,
            retries=self._retries,
            redactor=self._redactor,
        )
        if hooked is None:
            return await handler(args)

        gate = CallGate.create(
            ctx,
            call,
            policy=self._permissions,
            context=hooked.context,
            tool=hooked.ovid_tool,
            tool_def=tool_def,
            original=hooked.call,
        )
        hooked, args = await hooked.run_before_hooks(ctx, args, gate)
        is_answered = await gate.check(hooked.call)
        await hooked.run_start_hooks()

        try:
            value = await gate.start_tool(hooked.call, args, handler, is_answered=is_answered)
        except SkipToolExecution, CallDeferred, ApprovalRequired:
            raise
        except Exception as error:
            return await hooked.run_error_hooks(error)

        return await hooked.run_after_hooks(value)


@dataclass(frozen=True, slots=True)
class _HookedCall[Deps]:
    hooks: tuple[BaseToolHook[Deps], ...]
    context: ToolExecutionContext[Deps]
    call: ToolCall
    tool: ToolsetTool[Deps]
    ovid_tool: BaseTool[Deps, Any, Any] | None
    retries: AgentRetryPolicy

    @classmethod
    def start(
        cls,
        ctx: PydanticRunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        hooks: tuple[BaseToolHook[Deps], ...],
        capability_id: str | None,
        retries: AgentRetryPolicy,
        redactor: SecretRedactor,
    ) -> _HookedCall[Deps] | None:
        """Return `None` for an Ovid tool call with invalid arguments, which the tool reports without hooks."""
        manager = ctx.tool_manager
        assert manager is not None and manager.tools is not None
        tool = manager.tools[call.tool_name]
        toolset = tool.toolset
        ovid_tool = toolset.get_listed_tool(call.tool_name) if isinstance(toolset, PydanticAIToolsetAdapter) else None
        try:
            if ovid_tool is not None:
                ovid_tool.args_type.model_validate(args)
        except ValidationError:
            return None

        mcp = {'annotations', 'meta'} <= (tool_def.metadata or {}).keys()
        tool_call = ToolCall(
            tool_name=call.tool_name,
            tool_call_id=call.tool_call_id,
            arguments=to_jsonable_python(args, fallback=str),
            tool_id=ovid_tool.id if ovid_tool is not None else None,
            capability_id=capability_id,
            source='ovid' if ovid_tool is not None else 'mcp' if mcp else 'external',
            effect=resolve_effect(tool_def),
        )

        events = PydanticAIToolEvents(
            ctx=ctx, capability_id=capability_id, deferred_capability_id=tool_def.capability_id, redactor=redactor
        )
        context = build_tool_context_from_pydantic(ctx, events=events, redactor=redactor)

        return cls(hooks, context, tool_call, tool, ovid_tool, retries)

    async def run_before_hooks(
        self,
        ctx: PydanticRunContext[Deps],
        args: ValidatedToolArgs,
        gate: CallGate[Deps],
    ) -> tuple[_HookedCall[Deps], ValidatedToolArgs]:
        """Chain `handle_before_tool` in order, and stop at the first denial or approval request."""
        hooked = self
        for hook in self.hooks:
            try:
                decision = await hook.handle_before_tool(hooked.context, hooked.call)
            except Exception as error:
                raise self._build_hook_denial(hook, error) from error
            if isinstance(decision, Deny):
                raise SkipToolExecution(ToolDenied(decision.message))
            if isinstance(decision, RequireApproval) and not self.context.approved:
                await gate.check(hooked.call, question=decision)
            if isinstance(decision, Proceed):
                try:
                    validator = hooked.tool.args_validator
                    args = validator.validate_json(to_json(decision.arguments), context=ctx.validation_context)
                    if hooked.ovid_tool is not None:
                        hooked.ovid_tool.args_type.model_validate(args)
                except ValidationError as error:
                    message = format_invalid_arguments_message(
                        hooked.call.tool_name, error, hooked.retries.error_max_chars, hooked.context.redactor
                    )
                    raise SkipToolExecution(ToolDenied(message)) from error
                hooked = replace(hooked, call=hooked.call.model_copy(update={'arguments': decision.arguments}))

        return hooked, args

    async def run_start_hooks(self) -> None:
        for hook in self.hooks:
            try:
                await hook.handle_tool_start(self.context, self.call)
            except Exception as error:
                raise self._build_hook_denial(hook, error) from error

    async def run_after_hooks[Result](self, value: Result) -> Result | ToolReturn[Any]:
        """Give each `handle_after_tool` the current result. A rewrite replaces the whole result."""
        current = convert_tool_result_from_pydantic(value)
        rewritten = False
        for hook in self.hooks:
            try:
                result = await hook.handle_after_tool(self.context, self.call, current)
            except Exception as error:
                raise self._build_hook_failure(hook) from error
            if result is not None:
                current, rewritten = result, True

        return convert_tool_result_to_pydantic(current) if rewritten else value

    async def run_error_hooks(self, error: Exception) -> ToolReturn[Any]:
        """Give the failure to each `handle_tool_error`. The first result recovers the call. A retry is no failure."""
        cause: BaseException | None = error
        while cause is not None and not isinstance(cause, ToolExecutionError):
            cause = cause.__cause__
        if isinstance(cause, ToolExecutionError):
            failure = cause
        elif isinstance(error, _RETRY_SIGNALS):
            raise error
        else:
            failure = ToolExecutionError(f'Tool {self.call.tool_id or self.call.tool_name!r} failed')
            failure.__cause__ = error
        for hook in self.hooks:
            try:
                result = await hook.handle_tool_error(self.context, self.call, failure)
            except Exception as hook_error:
                raise self._build_hook_failure(hook) from hook_error
            if result is not None:
                return convert_tool_result_to_pydantic(result)

        raise error

    def _build_hook_failure(self, hook: BaseToolHook[Deps]) -> ToolFailed | ToolExecutionError:
        message = f'Tool call failed: hook {type(hook).__name__} failed.'

        return ToolExecutionError(message) if self.retries.tool_failures == 'raise' else ToolFailed(message)

    def _build_hook_denial(self, hook: BaseToolHook[Deps], error: Exception) -> SkipToolExecution:
        """Build the denial with the text of a `ToolExecutionError`, because a hook writes that text for the model."""
        message = f'Tool call denied: hook {type(hook).__name__} failed.'
        if isinstance(error, ToolExecutionError):
            message = f'{message} {self.context.redactor.redact(str(error))}'[: self.retries.error_max_chars]

        return SkipToolExecution(ToolDenied(message))
