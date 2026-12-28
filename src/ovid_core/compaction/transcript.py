import json

from pydantic import JsonValue

from ovid_core.messages.media import count_images, get_user_content_text, strip_file_data
from ovid_core.messages.models import (
    AgentMessage,
    CapabilityLoadCallPart,
    CapabilityLoadReturnPart,
    CompactionPart,
    FilePart,
    MessagePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    OpaqueRequestPart,
    OpaqueResponsePart,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolArguments,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)


# The pieces of one transcript row stay apart, so a token estimate adds their lengths without a copy of the text.
type _Row = tuple[str, ...]


def serialize_conversation(messages: tuple[AgentMessage, ...]) -> str:
    """Return the messages as text for a summary request.

    A placeholder replaces each file, and a tool result keeps its first 2,000 characters.
    The text leaves out thinking and the summary of an earlier compaction, which `SummaryRequest.previous` holds.
    """
    return '\n\n'.join(
        ''.join(map(_truncate, row) if isinstance(part, ToolReturnPart | NativeToolReturnPart) else row)
        for message in messages
        for part in message.parts
        if (row := _build_request_row(part) or _build_response_row(part))
    )


def estimate_message_tokens(message: AgentMessage) -> int:
    """Estimate four characters per token, plus a fixed cost for each image that a placeholder replaces.

    The estimate counts the full tool results, the thinking and the summary that `serialize_conversation` shortens or
    leaves out, because the model reads them.
    """
    rows = [
        row
        for part in message.parts
        if (row := _build_request_row(part) or _build_response_row(part) or _build_unserialized_row(part))
    ]
    length = sum(len(piece) for row in rows for piece in row) + 2 * max(0, len(rows) - 1)
    return max(1, (length + 3) // 4) + 1_600 * count_images(message)


def get_summary_text(part: MessagePart) -> str | None:
    """Return the summary that an application or a capability wrote, and `None` for the summary of a provider."""
    if isinstance(part, CompactionPart) and part.provider_name is None:
        return part.content
    if isinstance(part, OpaqueRequestPart) and part.part_kind == 'compaction':
        content = part.payload.get('content')
        return content if isinstance(content, str) else None
    return None


def _build_request_row(part: MessagePart) -> _Row:
    if isinstance(part, UserPromptPart):
        return '[User]: ', get_user_content_text(part.content)
    if isinstance(part, SystemPromptPart):
        return '[System]: ', part.content
    if isinstance(part, ToolReturnPart):
        return _build_tool_result_row('Tool result', part)
    if isinstance(part, RetryPromptPart):
        return '[Retry]: ', part.content
    if isinstance(part, CapabilityLoadReturnPart) and part.instructions:
        return '[Capability instructions]: ', part.instructions
    if isinstance(part, OpaqueRequestPart):
        return _build_opaque_row(part)
    return ()


def _build_response_row(part: MessagePart) -> _Row:
    if isinstance(part, TextPart):
        return '[Assistant]: ', part.content
    if isinstance(part, ToolCallPart):
        return f'[Assistant tool call]: {part.tool_name}(', _format_json(part.arguments), ')'
    if isinstance(part, NativeToolCallPart):
        return f'[Assistant native tool call]: {part.tool_name}(', _format_json(part.arguments), ')'
    if isinstance(part, NativeToolReturnPart):
        return _build_tool_result_row('Native tool result', part)
    if isinstance(part, FilePart):
        return '[Assistant file]: ', get_user_content_text((part.content,))
    if isinstance(part, CapabilityLoadCallPart):
        return '[Capability load]: ', part.capability_id
    if isinstance(part, OpaqueResponsePart):
        return '[Provider part]: ', part.part_kind
    if isinstance(part, CompactionPart) and part.content and part.provider_name is not None:
        return '[Provider summary]: ', part.content
    return ()


def _build_unserialized_row(part: MessagePart) -> _Row:
    text = part.content if isinstance(part, ThinkingPart) else get_summary_text(part)
    return () if text is None else (text,)


def _build_tool_result_row(label: str, part: ToolReturnPart | NativeToolReturnPart) -> _Row:
    outcome = '' if part.outcome == 'success' else f' ({part.outcome})'
    return f'[{label} {part.tool_name}{outcome}]: ', _format_json(strip_file_data(part.content))


def _build_opaque_row(part: OpaqueRequestPart) -> _Row:
    content = strip_file_data(part.payload.get('content'))
    if part.part_kind == 'user-prompt':
        return '[User]: ', _format_json(content)
    if part.part_kind == 'retry-feedback':
        return '[Retry]: ', _format_json(content)
    if part.part_kind == 'instruction-delta' and content and str(part.payload.get('id')).startswith('capability:'):
        return '[Capability instructions]: ', _format_json(content)
    return ()


def _format_json(value: JsonValue | ToolArguments) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _truncate(value: str) -> str:
    if len(value) <= 2_000:
        return value
    return f'{value[:2_000]}\n\n[... {len(value) - 2_000} more characters truncated]'
