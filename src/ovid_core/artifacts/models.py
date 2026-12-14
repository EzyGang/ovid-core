import re
from abc import abstractmethod
from pathlib import Path
from typing import Protocol

from pydantic import Field

from ovid_core.models import BaseModel
from ovid_core.runtime.identifiers import ConversationId


_ADDRESS = re.compile(r'artifact://([0-9a-f]{16})')


class Artifact(BaseModel):
    id: str = Field(pattern=r'^[0-9a-f]{16}$')
    address: str
    path: Path


class ArtifactStore(Protocol):
    """Keep the full text of long tool output as files, keyed by the conversation ID and an artifact ID."""

    @abstractmethod
    async def create_artifact(self, conversation_id: ConversationId) -> Artifact:
        """Reserve a new ID and file path. The parent folder exists with mode 0o700. The file does not exist yet."""

    @abstractmethod
    async def write_artifact(self, conversation_id: ConversationId, text: str) -> Artifact:
        """Write the UTF-8 text as a new artifact file with mode 0o600."""

    @abstractmethod
    async def find_artifact(self, conversation_id: ConversationId, artifact_id: str) -> Artifact | None:
        """Return the artifact when its file exists for this conversation, and `None` for an unknown or bad ID."""


def get_artifact_id(address: str) -> str | None:
    match = _ADDRESS.fullmatch(address)

    return None if match is None else match.group(1)
