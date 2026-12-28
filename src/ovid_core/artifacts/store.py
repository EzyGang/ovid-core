import asyncio
import contextlib
import hashlib
import os
import secrets
import time
from datetime import timedelta
from pathlib import Path

from ovid_core.artifacts.models import Artifact, get_artifact_id
from ovid_core.runtime.identifiers import ConversationId


_CLEANUP_INTERVAL_SECONDS = 3600


class FileArtifactStore:
    """Keep each artifact as `<root>/<conversation digest>/<id>.txt`, readable only by the owner.

    The store removes artifact files older than `keep_for` at most once an hour, in the worker thread of a write.
    """

    def __init__(self, root: Path, *, keep_for: timedelta) -> None:
        self._root = root
        self._keep_for = keep_for
        self._cleaned_at: float | None = None

    async def create_artifact(self, conversation_id: ConversationId) -> Artifact:
        artifact = self._build_artifact(conversation_id, secrets.token_hex(8))
        await asyncio.to_thread(self._prepare_folder_sync, artifact.path.parent, self._get_cleanup_cutoff())

        return artifact

    async def write_artifact(self, conversation_id: ConversationId, text: str) -> Artifact:
        artifact = await self.create_artifact(conversation_id)
        await asyncio.to_thread(self._write_sync, artifact.path, text)

        return artifact

    async def find_artifact(self, conversation_id: ConversationId, artifact_id: str) -> Artifact | None:
        if get_artifact_id(f'artifact://{artifact_id}') is None:
            return None

        artifact = self._build_artifact(conversation_id, artifact_id)

        return artifact if await asyncio.to_thread(artifact.path.is_file) else None

    def _build_artifact(self, conversation_id: ConversationId, artifact_id: str) -> Artifact:
        folder = hashlib.sha256(str(conversation_id).encode()).hexdigest()[:32]
        path = self._root / folder / f'{artifact_id}.txt'

        return Artifact(id=artifact_id, address=f'artifact://{artifact_id}', path=path)

    def _get_cleanup_cutoff(self) -> float | None:
        """Return the modification time before which files expire, or `None` when the last cleanup is recent."""
        now = time.monotonic()
        if self._cleaned_at is not None and now - self._cleaned_at < _CLEANUP_INTERVAL_SECONDS:
            return None

        self._cleaned_at = now

        return time.time() - self._keep_for.total_seconds()

    def _prepare_folder_sync(self, folder: Path, cutoff: float | None) -> None:
        if cutoff is not None:
            for path in self._root.glob('*/*.txt'):
                # Another store on the same root can remove the file between the listing and the removal.
                with contextlib.suppress(FileNotFoundError):
                    if path.stat().st_mtime < cutoff:
                        path.unlink()
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    @staticmethod
    def _write_sync(path: Path, text: str) -> None:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, 'w', encoding='utf-8', errors='replace', newline='') as target:
                target.write(text)
        except OSError:
            path.unlink()
            raise
