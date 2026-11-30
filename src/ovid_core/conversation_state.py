from abc import abstractmethod
from typing import Protocol, runtime_checkable
from uuid import uuid4

from pydantic import JsonValue
from pydantic_core import from_json, to_json

from ovid_core.errors import PersistenceConflictError
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.services import AgentServiceKey


@runtime_checkable
class ConversationStateStore(Protocol):
    """Store one revisioned JSON value per conversation and namespace."""

    @abstractmethod
    async def load(self, conversation_id: ConversationId, namespace: str) -> tuple[JsonValue, str] | None: ...

    @abstractmethod
    async def save(
        self,
        conversation_id: ConversationId,
        namespace: str,
        value: JsonValue,
        *,
        expected_revision: str | None,
    ) -> str:
        """Save the value and return its new revision.

        `expected_revision=None` saves only when no value exists. A mismatch raises `PersistenceConflictError`.
        """


CONVERSATION_STATE_SERVICE_KEY = AgentServiceKey(
    id='ovid_core.conversation_state',
    api_version=1,
    value_type=ConversationStateStore,
)


class InMemoryConversationStateStore:
    def __init__(self) -> None:
        self._values: dict[tuple[ConversationId, str], tuple[bytes, str]] = {}

    async def load(self, conversation_id: ConversationId, namespace: str) -> tuple[JsonValue, str] | None:
        record = self._values.get((conversation_id, namespace))
        if record is None:
            return None

        payload, revision = record
        return from_json(payload), revision

    async def save(
        self,
        conversation_id: ConversationId,
        namespace: str,
        value: JsonValue,
        *,
        expected_revision: str | None,
    ) -> str:
        key = (conversation_id, namespace)
        current = self._values.get(key)
        current_revision = None if current is None else current[1]

        if current_revision != expected_revision:
            raise PersistenceConflictError('conversation state changed before it could be saved')

        revision = str(uuid4())
        self._values[key] = (to_json(value), revision)
        return revision
