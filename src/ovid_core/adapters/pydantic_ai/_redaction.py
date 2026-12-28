from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any

from pydantic import ValidationError
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering, ValidatedToolArgs
from pydantic_ai.exceptions import ModelRetry, SkipToolExecution, ToolFailed, ToolFailedError, ToolRetryError
from pydantic_ai.messages import ToolCallPart, ToolReturn
from pydantic_ai.tools import ToolDefinition, ToolDenied

from ovid_core.adapters.pydantic_ai._code_mode import CodeModeAdapter
from ovid_core.adapters.pydantic_ai._tool_execution import (
    convert_tool_result_from_pydantic,
    convert_tool_result_to_pydantic,
)
from ovid_core.redaction import SecretRedactor


class RawResultRedaction[Deps](AbstractCapability[Deps]):
    """Redact a tool result before each other capability, so an output limit never cuts a secret into parts."""

    def __init__(self, redactor: SecretRedactor) -> None:
        self.id = 'ovid_core.raw_result_redaction'
        self._redactor = redactor

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='innermost')

    async def after_tool_execute[Result](
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Result,
    ) -> Result | ToolReturn[Any]:
        del ctx, call, tool_def, args
        return redact_tool_result(result, self._redactor)


class ToolOutcomeRedaction[Deps](AbstractCapability[Deps]):
    """Redact what a tool call gives to the model, the events and the history, after all hooks and capabilities."""

    def __init__(self, redactor: SecretRedactor) -> None:
        self.id = 'ovid_core.tool_outcome_redaction'
        self._redactor = redactor

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='outermost', wraps=(CodeModeAdapter,))

    async def wrap_tool_execute[Result](
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
    ) -> Result | ToolReturn[Any]:
        del ctx, call, tool_def
        try:
            result = await handler(args)
        except Exception as error:
            redacted = redact_tool_error(error, self._redactor)
            if redacted is error:
                raise
            raise redacted from error

        return redact_tool_result(result, self._redactor)


def redact_tool_result[Result](value: Result, redactor: SecretRedactor) -> Result | ToolReturn[Any]:
    returned = value if isinstance(value, ToolReturn) else ToolReturn(return_value=value)
    result = convert_tool_result_from_pydantic(returned)
    update = {
        'content': redactor.redact_json(result.content),
        'metadata': redactor.redact_json(result.metadata),
    }
    if update == {'content': result.content, 'metadata': result.metadata}:
        return value

    redacted = convert_tool_result_to_pydantic(result.model_copy(update=update))
    return replace(returned, return_value=redacted.return_value, metadata=redacted.metadata)


def redact_tool_error(error: Exception, redactor: SecretRedactor) -> Exception:
    """Return the error itself, or an error of the same meaning with a redacted text."""
    if isinstance(error, SkipToolExecution):
        denied = error.result
        if isinstance(denied, ToolDenied):
            return SkipToolExecution(replace(denied, message=redactor.redact(denied.message)))
        return SkipToolExecution(redact_tool_result(denied, redactor))

    text = str(error)
    redacted = redactor.redact(text)
    if redacted == text:
        return error
    # The text of these two errors is the content of their part, also when it is a list of validation errors.
    if isinstance(error, ToolRetryError):
        return ToolRetryError(replace(error.tool_retry, content=redacted))
    if isinstance(error, ToolFailedError):
        return ToolFailedError(replace(error.tool_failed, content=redacted))
    if isinstance(error, ModelRetry | ValidationError):
        return ModelRetry(redacted)
    if isinstance(error, ToolFailed):
        return ToolFailed(redacted)

    # The type tells the caller how the run ends, and an exception of another package can have any constructor.
    error.args = (redacted,)
    return error
