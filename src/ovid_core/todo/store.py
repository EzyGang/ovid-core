import asyncio
from abc import abstractmethod
from typing import Protocol
from uuid import uuid4

from pydantic import ValidationError

from ovid_core.conversation_state import ConversationStateStore
from ovid_core.errors import PersistenceConflictError, PersistenceError
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.todo.errors import TodoConflictError, TodoStoreError
from ovid_core.todo.models import TodoPhase, TodoState


class TodoStore(Protocol):
    @abstractmethod
    async def load(self, conversation_id: ConversationId) -> TodoState | None: ...

    @abstractmethod
    async def save(
        self,
        conversation_id: ConversationId,
        phases: tuple[TodoPhase, ...],
        *,
        expected_revision: str | None,
    ) -> TodoState: ...


class InMemoryTodoStore:
    def __init__(self) -> None:
        self._states: dict[ConversationId, TodoState] = {}
        self._lock = asyncio.Lock()

    async def load(self, conversation_id: ConversationId) -> TodoState | None:
        async with self._lock:
            return self._states.get(conversation_id)

    async def save(
        self,
        conversation_id: ConversationId,
        phases: tuple[TodoPhase, ...],
        *,
        expected_revision: str | None,
    ) -> TodoState:
        async with self._lock:
            current = self._states.get(conversation_id)
            current_revision = None if current is None else current.revision

            if current_revision != expected_revision:
                raise TodoConflictError('todo state changed before it could be saved')

            state = TodoState(phases=phases, revision=str(uuid4()))
            self._states[conversation_id] = state
            return state


class StateBackedTodoStore:
    def __init__(self, state: ConversationStateStore, namespace: str = 'ovid.todo') -> None:
        self._state = state
        self._namespace = namespace

    async def load(self, conversation_id: ConversationId) -> TodoState | None:
        try:
            record = await self._state.load(conversation_id, self._namespace)
        except PersistenceError as error:
            raise TodoStoreError('todo state could not be loaded') from error
        if record is None:
            return None

        value, revision = record
        try:
            return TodoState.model_validate(value).model_copy(update={'revision': revision})
        except ValidationError as error:
            raise TodoStoreError('stored todo state is invalid') from error

    async def save(
        self,
        conversation_id: ConversationId,
        phases: tuple[TodoPhase, ...],
        *,
        expected_revision: str | None,
    ) -> TodoState:
        state = TodoState(phases=phases)
        value = state.model_dump(mode='json', exclude={'revision'})
        try:
            revision = await self._state.save(
                conversation_id, self._namespace, value, expected_revision=expected_revision
            )
        except PersistenceConflictError as error:
            raise TodoConflictError('todo state changed before it could be saved') from error
        except PersistenceError as error:
            raise TodoStoreError('todo state could not be saved') from error

        return state.model_copy(update={'revision': revision})
