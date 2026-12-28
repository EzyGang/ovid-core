from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, cast

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, ToolSearch, ValidatedToolArgs
from pydantic_ai.exceptions import ToolFailedError, ToolRetryError
from pydantic_ai.messages import ToolCallPart, ToolReturn, ToolReturnPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset

from ovid_core.adapters.pydantic_ai._code_mode_api import ApiToolset
from ovid_core.adapters.pydantic_ai._code_mode_toolset import (
    RUN_CODE_TOOL_NAME,
    CodeCall,
    OvidCodeModeToolset,
    describe_failure,
    is_scriptable,
)
from ovid_core.capabilities.integrations import CodeModeCapabilityConfig
from ovid_core.redaction import SecretRedactor


current_code_parent: ContextVar[str | None] = ContextVar('current_code_parent', default=None)


@dataclass(kw_only=True)
class CodeModeAdapter[Deps](AbstractCapability[Deps]):
    config: CodeModeCapabilityConfig
    redactor: SecretRedactor = field(repr=False)
    _calls: dict[str, dict[str, CodeCall]] = field(default_factory=dict, init=False, repr=False)

    def get_ordering(self) -> CapabilityOrdering:
        """Wrap `ToolSearch`, so that a tool joins the `run_code` catalog when a search or a load reveals it."""
        return CapabilityOrdering(position='outermost', wraps=[ToolSearch])

    async def for_run(self, ctx: RunContext[Deps]) -> CodeModeAdapter[Deps]:
        del ctx
        return replace(self)

    def get_wrapper_toolset(self, toolset: AbstractToolset[Deps]) -> AbstractToolset[Deps]:
        config = self.config

        return OvidCodeModeToolset[Deps](
            wrapped=ApiToolset[Deps](toolset),
            tool_selector=partial(is_scriptable, config.tools),
            max_tool_calls=config.max_tool_calls,
            resource_limits={
                'max_duration_seconds': config.max_duration_seconds,
                'max_memory': config.max_memory_bytes,
            },
            dynamic_catalog=True,
            capability=self,
            calls=self._calls,
            redactor=self.redactor,
        )

    async def wrap_tool_execute[Result](
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
    ) -> Result | ToolReturn[Any]:
        del ctx, tool_def
        if call.tool_name != RUN_CODE_TOOL_NAME:
            return await handler(args)

        token = current_code_parent.set(call.tool_call_id)
        try:
            result = cast(ToolReturn[Any], await handler(args))
        except ToolRetryError as error:
            assert isinstance(error.tool_retry, ToolReturnPart)
            raise ToolRetryError(self._describe_calls(error.tool_retry)) from error
        except ToolFailedError as error:
            raise ToolFailedError(self._describe_calls(error.tool_failed)) from error
        finally:
            current_code_parent.reset(token)

        records = [record.model_dump(mode='json') for record in self._calls.pop(call.tool_call_id, {}).values()]
        return replace(result, metadata={'ovid_code_calls': records})

    def _describe_calls(self, failed: ToolReturnPart) -> ToolReturnPart:
        """Report the files that the script changed before it failed, because these changes stay."""
        calls = self._calls.pop(failed.tool_call_id, {})
        changed = dict.fromkeys(path for call in calls.values() for path in call.changed_paths)

        return replace(
            failed,
            content=describe_failure(str(failed.content), calls),
            metadata={'changed_paths': [*changed]} if changed else None,
        )
