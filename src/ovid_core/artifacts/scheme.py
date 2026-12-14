import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ovid_core.artifacts.models import ArtifactStore, get_artifact_id
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSpec
from ovid_core.tools.base import ToolExecutionContext


@dataclass(frozen=True, slots=True)
class ArtifactSchemeHandler:
    """Read `artifact://<id>` as the full text of a long tool output of the current conversation.

    The handler reads the file line by line, so a large artifact never loads into memory as a whole.
    """

    store: ArtifactStore
    id: str = 'artifact'
    scheme: str = 'artifact'
    spec: ResourceSpec = ResourceSpec(backing='virtual', selectors='lines', immutable=True)

    def get_prompt_doc(self) -> str:
        return 'reads the full text of a long tool output that Ovid saved as an artifact. Use offset and limit.'

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        artifact_id = get_artifact_id(url)
        artifact = None
        if artifact_id is not None:
            artifact = await self.store.find_artifact(context.run.conversation_id, artifact_id)
        if artifact is None:
            raise ResourceReadError('not_found', f'No artifact {url} in this conversation.')

        try:
            return await asyncio.to_thread(_read_window, artifact.path, request, limits.output_chars)
        except FileNotFoundError:
            raise ResourceReadError('not_found', f'The artifact {url} expired.') from None


def _read_window(path: Path, request: ResourceRequest, output_chars: int) -> Resource:
    """Keep whole lines of the window within `output_chars`, and count every line of the file for `total`."""
    start = request.offset or 1
    stop = None if request.limit is None else start - 1 + request.limit
    parts: list[str] = []
    size = 0
    end = start - 1
    truncated = False
    total = 0
    with path.open(encoding='utf-8', errors='replace') as source:
        for total, line in enumerate(source, start=1):
            if total < start or truncated or (stop is not None and total > stop):
                continue
            if size + len(line) > output_chars:
                truncated = True
                if parts:
                    continue
                line = line[:output_chars]
            parts.append(line)
            size += len(line)
            end = total

    return Resource(
        text=''.join(parts),
        offset=start,
        next_offset=end + 1 if end < total else None,
        total=total,
        truncated=truncated,
    )
