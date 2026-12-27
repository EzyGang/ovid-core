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
    ToolArguments,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)


def serialize_conversation(messages: tuple[AgentMessage, ...]) -> str:
    """Return the messages as text for a summary request.

    A placeholder replaces each file, and a tool result keeps its first 2,000 characters.
    The text leaves out thinking and the summary of an earlier compaction, which `SummaryRequest.previous` holds.
    """
    return '\n\n'.join(
        row
        for message in messages
        for part in message.parts
        if (row := _format_request_row(part) or _format_response_row(part))
    )


def estimate_message_tokens(message: AgentMessage) -> int:
    """Estimate four characters per token, plus a fixed cost for each image that a placeholder replaces."""
    summaries = (get_summary_text(part) for part in message.parts)
    length = len(serialize_conversation((message,))) + sum(len(text) for text in summaries if text is not None)
    return max(1, (length + 3) // 4) + 1_600 * count_images(message)


def get_summary_text(part: MessagePart) -> str | None:
    """Return the summary that an application or a capability wrote, and `None` for the summary of a provider."""
    if isinstance(part, CompactionPart) and part.provider_name is None:
        return part.content
    if isinstance(part, OpaqueRequestPart) and part.part_kind == 'compaction':
        content = part.payload.get('content')
        return content if isinstance(content, str) else None
    return None


def _format_request_row(part: MessagePart) -> str | None:
    if isinstance(part, UserPromptPart):
        return f'[User]: {get_user_content_text(part.content)}'
    if isinstance(part, SystemPromptPart):
        return f'[System]: {part.content}'
    if isinstance(part, ToolReturnPart):
        return _format_tool_result_row('Tool result', part)
    if isinstance(part, RetryPromptPart):
        return f'[Retry]: {part.content}'
    if isinstance(part, CapabilityLoadReturnPart) and part.instructions:
        return f'[Capability instructions]: {part.instructions}'
    if isinstance(part, OpaqueRequestPart):
        return _format_opaque_row(part)
    return None


def _format_response_row(part: MessagePart) -> str | None:
    if isinstance(part, TextPart):
        return f'[Assistant]: {part.content}'
    if isinstance(part, ToolCallPart):
        return f'[Assistant tool call]: {part.tool_name}({_format_json(part.arguments)})'
    if isinstance(part, NativeToolCallPart):
        return f'[Assistant native tool call]: {part.tool_name}({_format_json(part.arguments)})'
    if isinstance(part, NativeToolReturnPart):
        return _format_tool_result_row('Native tool result', part)
    if isinstance(part, FilePart):
        return f'[Assistant file]: {get_user_content_text((part.content,))}'
    if isinstance(part, CapabilityLoadCallPart):
        return f'[Capability load]: {part.capability_id}'
    if isinstance(part, OpaqueResponsePart):
        return f'[Provider part]: {part.part_kind}'
    if isinstance(part, CompactionPart) and part.content and part.provider_name is not None:
        return f'[Provider summary]: {part.content}'
    return None


def _format_tool_result_row(label: str, part: ToolReturnPart | NativeToolReturnPart) -> str:
    outcome = '' if part.outcome == 'success' else f' ({part.outcome})'
    return f'[{label} {part.tool_name}{outcome}]: {_truncate(_format_json(strip_file_data(part.content)))}'


def _format_opaque_row(part: OpaqueRequestPart) -> str | None:
    content = strip_file_data(part.payload.get('content'))
    if part.part_kind == 'user-prompt':
        return f'[User]: {_format_json(content)}'
    if part.part_kind == 'retry-feedback':
        return f'[Retry]: {_format_json(content)}'
    if part.part_kind == 'instruction-delta' and content and str(part.payload.get('id')).startswith('capability:'):
        return f'[Capability instructions]: {_format_json(content)}'
    return None


def _format_json(value: JsonValue | ToolArguments) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def _truncate(value: str) -> str:
    if len(value) <= 2_000:
        return value
    return f'{value[:2_000]}\n\n[... {len(value) - 2_000} more characters truncated]'
