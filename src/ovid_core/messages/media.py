from urllib.parse import urlsplit

from pydantic import JsonValue

from ovid_core.messages.content import BinaryContent, ImageUrl, TextContent, UserContent
from ovid_core.messages.models import (
    AgentMessage,
    FilePart,
    NativeToolReturnPart,
    OpaqueRequestPart,
    ToolReturnPart,
    UserPromptPart,
)


def get_user_content_text(content: str | tuple[UserContent, ...]) -> str:
    """Return the content as text, with a placeholder without data or address for each file."""
    if isinstance(content, str):
        return content

    rows: list[str] = []
    for item in content:
        if isinstance(item, TextContent):
            rows.append(item.content)
        elif isinstance(item, BinaryContent):
            rows.append(_format_binary_placeholder(item.media_type, len(item.data)))
        else:
            rows.append(_format_url_placeholder(item.kind, item.media_type, item.url))
    return '\n'.join(rows)


def get_prompt_text(content: str | tuple[UserContent, ...]) -> str:
    """Return only the text that the user wrote, without a placeholder for a file."""
    if isinstance(content, str):
        return content

    return '\n'.join(item.content for item in content if isinstance(item, TextContent))


def strip_file_data(value: JsonValue) -> JsonValue:
    """Replace each Pydantic AI file object in tool content with a placeholder that holds no file data."""
    if isinstance(value, list):
        return [strip_file_data(item) for item in value]
    if not isinstance(value, dict):
        return value

    kind, data, url = value.get('kind'), value.get('data'), value.get('url')
    media_type = value.get('media_type')
    known_media_type = media_type if isinstance(media_type, str) else None
    if kind == 'binary' and isinstance(data, str):
        return _format_binary_placeholder(known_media_type or 'unknown media type', len(data.rstrip('=')) * 3 // 4)
    if kind in {'image-url', 'audio-url', 'video-url', 'document-url'} and isinstance(url, str):
        return _format_url_placeholder(str(kind), known_media_type, url)
    if kind == 'uploaded-file' and isinstance(value.get('file_id'), str):
        return f'[uploaded-file: {known_media_type or "unknown media type"}]'
    return {key: strip_file_data(item) for key, item in value.items()}


def count_images(message: AgentMessage) -> int:
    count = 0
    for part in message.parts:
        if isinstance(part, UserPromptPart) and not isinstance(part.content, str):
            count += sum(_is_image(item) for item in part.content)
        elif isinstance(part, FilePart):
            count += _is_image(part.content)
        elif isinstance(part, ToolReturnPart | NativeToolReturnPart):
            count += _count_tool_images(part.content)
        elif isinstance(part, OpaqueRequestPart):
            count += _count_tool_images(part.payload.get('content'))
    return count


def _is_image(item: UserContent) -> bool:
    return isinstance(item, ImageUrl) or (isinstance(item, BinaryContent) and item.media_type.startswith('image/'))


def _count_tool_images(value: JsonValue) -> int:
    if isinstance(value, list):
        return sum(_count_tool_images(item) for item in value)
    if not isinstance(value, dict):
        return 0

    kind = value.get('kind')
    if kind == 'image-url' and isinstance(value.get('url'), str):
        return 1
    if kind == 'binary' and isinstance(value.get('data'), str):
        return int(str(value.get('media_type')).startswith('image/'))
    return sum(_count_tool_images(item) for item in value.values())


def _format_binary_placeholder(media_type: str, size: int) -> str:
    return f'[binary: {media_type}, {size} bytes]'


def _format_url_placeholder(kind: str, media_type: str | None, url: str) -> str:
    try:
        host = urlsplit(url).hostname
    except ValueError:
        host = None
    return f'[{kind}: {media_type or host or "unknown host"}]'
