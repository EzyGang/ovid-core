import asyncio
from typing import Any

from pydantic import ValidationError
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry, ToolFailed
from pydantic_ai.messages import AudioUrl, BinaryContent, DocumentUrl, ImageUrl, ToolReturn, VideoUrl
from pydantic_core import to_jsonable_python

from ovid_core.adapters.pydantic_ai._tool_context import build_tool_context_from_pydantic
from ovid_core.adapters.pydantic_ai._user_content import (
    convert_user_content_item_from_pydantic,
    convert_user_content_to_pydantic,
)
from ovid_core.errors import (
    ToolApprovalRequired,
    ToolDeferred,
    ToolExecutionError,
    ToolRetryError,
    ToolTimeoutError,
    ToolValidationError,
)
from ovid_core.models import BaseModel
from ovid_core.policy import AgentRetryPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.tools.base import BaseTool, ToolEventSink
from ovid_core.tools.models import ToolResult


_FILE_TYPES = (BinaryContent, ImageUrl, AudioUrl, VideoUrl, DocumentUrl)


async def execute_tool[Deps](
    name: str,
    tool: BaseTool[Deps, Any, Any],
    raw_arguments: dict[str, Any],
    ctx: PydanticRunContext[Deps],
    retries: AgentRetryPolicy,
    events: ToolEventSink,
    redactor: SecretRedactor,
) -> ToolResult:
    context = build_tool_context_from_pydantic(ctx, events=events, redactor=redactor)
    arguments = _validate_arguments(name, tool, raw_arguments, retries, redactor)
    returning = retries.tool_failures == 'return'
    deadline = asyncio.timeout(tool.timeout_seconds)
    validating_result = False
    try:
        async with deadline:
            output = await tool.execute(context, arguments)
        validating_result = True
        return tool.result_type.model_validate(output)
    except ApprovalRequired, CallDeferred:
        raise
    except (ToolApprovalRequired, ToolDeferred) as error:
        raise _convert_to_upstream_deferral(error) from error
    except Exception as error:
        if returning and isinstance(error, (ModelRetry, ToolFailed)):
            raise
        expired = deadline.expired()
        failure, reply = _classify_failure(name, tool, error, expired, validating_result, retries, redactor)

    if not returning:
        raise failure

    raise reply from failure


def convert_tool_result_to_pydantic(result: ToolResult) -> ToolReturn[Any]:
    """Send `content` and `files` to the model, and keep `metadata` out of band."""
    content = [result.content, *convert_user_content_to_pydantic(result.files)] if result.files else result.content

    return ToolReturn(return_value=content, metadata=result.metadata or None)


def convert_tool_result_from_pydantic[Value](value: Value) -> ToolResult:
    """Split a Pydantic AI tool return into the model-visible `content`, the out-of-band `metadata`, and `files`."""
    returned = value if isinstance(value, ToolReturn) else ToolReturn(return_value=value)
    items = returned.return_value if isinstance(returned.return_value, list) else [returned.return_value]
    files = [item for item in items if isinstance(item, _FILE_TYPES)]
    data = [item for item in items if not isinstance(item, _FILE_TYPES)]

    return ToolResult.model_validate(
        {
            'content': to_jsonable_python(
                (data[0] if len(data) == 1 else data or None) if files else returned.return_value,
                fallback=str,
            ),
            'metadata': to_jsonable_python(returned.metadata or {}, fallback=str),
            'files': [convert_user_content_item_from_pydantic(item) for item in files],
        }
    )


def format_invalid_arguments_message(name: str, error: ValidationError, limit: int, redactor: SecretRedactor) -> str:
    lines = '\n'.join(
        f'{".".join(str(item) for item in detail["loc"]) or "arguments"}: {detail["msg"]}'
        for detail in error.errors(include_url=False)
    )

    return _truncate_text(redactor.redact(f'Invalid arguments for tool {name!r}:\n{lines}'), limit)


def _convert_to_upstream_deferral(error: ToolApprovalRequired | ToolDeferred) -> ApprovalRequired | CallDeferred:
    if isinstance(error, ToolApprovalRequired):
        return ApprovalRequired(error.metadata)

    return CallDeferred(error.metadata, kind=error.kind)


def _validate_arguments(
    name: str,
    tool: BaseTool[Any, Any, Any],
    raw_arguments: dict[str, Any],
    retries: AgentRetryPolicy,
    redactor: SecretRedactor,
) -> BaseModel:
    try:
        return tool.args_type.model_validate(raw_arguments)
    except ValidationError as error:
        if retries.tool_failures == 'raise':
            raise ToolValidationError(f'Invalid arguments for tool {tool.id!r}') from error

        raise ModelRetry(format_invalid_arguments_message(name, error, retries.error_max_chars, redactor)) from error


def _classify_failure(
    name: str,
    tool: BaseTool[Any, Any, Any],
    error: Exception,
    deadline_expired: bool,
    invalid_result: bool,
    retries: AgentRetryPolicy,
    redactor: SecretRedactor,
) -> tuple[ToolExecutionError, ModelRetry | ToolFailed]:
    limit = retries.error_max_chars
    if isinstance(error, ToolExecutionError) and not isinstance(error, TimeoutError):
        reply_type = ModelRetry if isinstance(error, ToolRetryError) else ToolFailed
        # The hooks and the caller of a failed run also get this error.
        error.args = (redactor.redact(str(error)),)
        return error, reply_type(_truncate_text(str(error), limit))

    failure = ToolExecutionError(f'Tool {tool.id!r} failed')
    detail = redactor.redact(f'failed: {type(error).__name__}: {error}')
    if invalid_result:
        detail = 'returned an invalid result'
    if isinstance(error, TimeoutError):
        failure = ToolTimeoutError(f'Tool {tool.id!r} timed out')
        detail = f'timed out after {tool.timeout_seconds}s' if deadline_expired else detail
    failure.__cause__ = error

    return failure, ToolFailed(_truncate_text(f'Tool {name!r} {detail}', limit))


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    marker = '... [truncated]'
    return f'{text[: max(limit - len(marker), 0)]}{marker}'[:limit]
