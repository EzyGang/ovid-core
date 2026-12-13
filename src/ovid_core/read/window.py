from typing import Any

from ovid_core.messages.content import BinaryContent
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest


def bound_resource(resource: Resource, request: ResourceRequest, limits: ResourceLimits) -> Resource:
    """Apply the line window, the output text limit, and the returned-file limit to one resource.

    The router selects the line window of a resource whose `offset` is `None`, and a text cut keeps whole lines.
    The handler of an unframed resource bounds its text, so the router does not cut it.
    A framed resource with an `offset` keeps its window, and the router cuts a text over `output_chars` as a safety net.
    """
    files = tuple(
        file for file in resource.files if not (isinstance(file, BinaryContent) and len(file.data) > limits.file_bytes)
    )
    update: dict[str, Any] = {'files': files, 'dropped_files': len(resource.files) - len(files)}
    if resource.offset is not None and (not resource.framed or len(resource.text) <= limits.output_chars):
        return resource.model_copy(update=update)
    if resource.offset is not None:
        cut = {'text': resource.text[: limits.output_chars], 'truncated': True, 'over_limit': True}
        return resource.model_copy(update={**update, **cut})

    lines = resource.text.splitlines(keepends=True)

    start = request.offset or 1
    stop = len(lines) if request.limit is None else min(len(lines), start - 1 + request.limit)
    text, count, cut = _fit_lines(lines[start - 1 : stop], limits.output_chars)
    end = start - 1 + count
    window = {
        'text': text,
        'offset': start,
        'next_offset': end + 1 if end < len(lines) else None,
        'total': len(lines),
        'truncated': cut,
    }

    return resource.model_copy(update={**update, **window})


def _fit_lines(lines: list[str], limit: int) -> tuple[str, int, bool]:
    """Return the whole lines that fit in `limit` characters, their count, and whether lines were cut."""
    size = 0
    for index, line in enumerate(lines):
        if size + len(line) <= limit:
            size += len(line)
            continue
        if index == 0:
            return line[:limit], 1, True

        return ''.join(lines[:index]), index, True

    return ''.join(lines), len(lines), False
