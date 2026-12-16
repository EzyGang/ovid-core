from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, cast

from pydantic import JsonValue
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, ToolSearch, ValidatedToolArgs
from pydantic_ai.exceptions import SkipToolExecution, ToolFailedError, ToolRetryError
from pydantic_ai.messages import ToolCallPart, ToolReturn
from pydantic_ai.tools import ToolDefinition, ToolDenied
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai_harness.code_mode import CodeModeToolset
from pydantic_core import to_jsonable_python

from ovid_core.adapters.pydantic_ai._code_mode_toolset import (
    RUN_CODE_TOOL_NAME,
    CodeCall,
    CodeCallOutcome,
    OvidCodeModeToolset,
    cut_strings,
    describe_failure,
    is_scriptable,
)
from ovid_core.adapters.pydantic_ai._events import OvidCapabilityToolEvent
from ovid_core.capabilities.integrations import CodeModeCapabilityConfig


current_code_parent: ContextVar[str | None] = ContextVar('current_code_parent', default=None)


@dataclass(kw_only=True)
class CodeModeAdapter[Deps](AbstractCapability[Deps]):
    config: CodeModeCapabilityConfig
    _calls: dict[str, dict[str, CodeCall]] = field(default_factory=dict, init=False, repr=False)

    def get_ordering(self) -> CapabilityOrdering:
        """Wrap `ToolSearch`, so that a tool joins the `run_code` catalog when a search or a load reveals it."""
        return CapabilityOrdering(position='outermost', wraps=[ToolSearch])

    async def for_run(self, ctx: RunContext[Deps]) -> CodeModeAdapter[Deps]:
        del ctx
        return replace(self)

    def get_wrapper_toolset(self, toolset: AbstractToolset[Deps]) -> AbstractToolset[Deps]:
        config = self.config
        code_mode = CodeModeToolset[Deps](
            wrapped=toolset,
            tool_selector=is_scriptable,
            max_tool_calls=config.max_tool_calls,
            resource_limits={
                'max_duration_seconds': config.max_duration_seconds,
                'max_memory': config.max_memory_bytes,
            },
            dynamic_catalog=True,
            capability=self,
        )

        return OvidCodeModeToolset[Deps](code_mode)

    async def wrap_tool_execute[Result](
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
    ) -> Result | ToolReturn[Any]:
        del tool_def
        parent = current_code_parent.get()
        if parent is not None:
            return await self._run_nested(ctx, parent, call, args, handler)
        if call.tool_name != RUN_CODE_TOOL_NAME:
            return await handler(args)

        token = current_code_parent.set(call.tool_call_id)
        try:
            result = cast(ToolReturn[Any], await handler(args))
        except ToolRetryError as error:
            retry = error.tool_retry
            calls = self._calls.pop(call.tool_call_id, {})
            raise ToolRetryError(replace(retry, content=describe_failure(str(retry.content), calls))) from error
        except ToolFailedError as error:
            failed = error.tool_failed
            calls = self._calls.pop(call.tool_call_id, {})
            raise ToolFailedError(replace(failed, content=describe_failure(str(failed.content), calls))) from error
        finally:
            current_code_parent.reset(token)

        records = [record.model_dump(mode='json') for record in self._calls.pop(call.tool_call_id, {}).values()]
        return replace(result, metadata={'ovid_code_calls': records})

    async def _run_nested[Result](
        self,
        ctx: RunContext[Deps],
        parent: str,
        call: ToolCallPart,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
    ) -> Result:
        calls = self._calls.setdefault(parent, {})
        arguments = cut_strings(to_jsonable_python(call.args_as_dict(), fallback=str))
        calls[call.tool_call_id] = CodeCall(
            tool_call_id=call.tool_call_id, tool_name=call.tool_name, arguments=arguments
        )
        await self._emit(ctx, parent, calls[call.tool_call_id], 'started')
        try:
            result = await handler(args)
        except SkipToolExecution as skip:
            message = skip.result.message if isinstance(skip.result, ToolDenied) else None
            await self._finish(ctx, parent, call, 'succeeded' if message is None else 'denied', message)
            raise
        except Exception as error:
            await self._finish(ctx, parent, call, 'failed', str(error))
            raise

        await self._finish(ctx, parent, call, 'succeeded', None)
        return result

    async def _finish(
        self, ctx: RunContext[Deps], parent: str, call: ToolCallPart, outcome: CodeCallOutcome, error: str | None
    ) -> None:
        calls = self._calls[parent]
        update = {'outcome': outcome, 'error': None if error is None else error[:500]}
        calls[call.tool_call_id] = record = calls[call.tool_call_id].model_copy(update=update)
        await self._emit(ctx, parent, record, outcome)

    async def _emit(self, ctx: RunContext[Deps], parent: str, record: CodeCall, state: str) -> None:
        payload: dict[str, JsonValue] = {
            'nested_tool_call_id': record.tool_call_id,
            'tool_name': record.tool_name,
            'state': state,
            'error': record.error,
        }
        await ctx.emit(
            OvidCapabilityToolEvent(
                event='code_mode.call',
                payload=payload,
                owner_capability_id=self.id,
                tool_call_id=parent,
                tool_name=RUN_CODE_TOOL_NAME,
            )
        )
