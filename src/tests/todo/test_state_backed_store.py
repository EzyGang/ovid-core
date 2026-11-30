import asyncio
from typing import cast

import pytest
from pytest_mock import MockerFixture

from ovid_core import PersistenceConflictError, PersistenceError
from ovid_core.conversation_state import ConversationStateStore, InMemoryConversationStateStore
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.todo.errors import TodoConflictError, TodoStoreError
from ovid_core.todo.models import TodoArgs, TodoItem, TodoPhase, TodoState
from ovid_core.todo.service import TodoService
from ovid_core.todo.store import StateBackedTodoStore


async def test_state_backed_store_keeps_todo_contract_in_its_namespace() -> None:
    state = InMemoryConversationStateStore()
    store = StateBackedTodoStore(state)
    conversation_id = ConversationId.new()
    phases = (TodoPhase(name='Plan', tasks=(TodoItem(content='Task'),)),)

    assert await store.load(conversation_id) is None

    initial = await store.save(conversation_id, phases, expected_revision=None)
    cleared = await store.save(conversation_id, (), expected_revision=initial.revision)

    assert initial.phases == phases
    assert initial.revision is not None
    assert cleared == TodoState(phases=(), revision=cleared.revision)
    assert cleared.revision not in {None, initial.revision}
    assert await store.load(conversation_id) == cleared
    assert await state.load(conversation_id, 'ovid.todo') == ({'phases': []}, cleared.revision)
    assert await StateBackedTodoStore(state, namespace='acme.todo').load(conversation_id) is None


async def test_state_backed_store_maps_conflicts_and_allows_one_competing_save() -> None:
    store = StateBackedTodoStore(InMemoryConversationStateStore())
    conversation_id = ConversationId.new()
    initial = await store.save(conversation_id, (), expected_revision=None)

    with pytest.raises(TodoConflictError, match='changed'):
        await store.save(conversation_id, (), expected_revision=None)

    results = await asyncio.gather(
        store.save(conversation_id, (TodoPhase(name='One'),), expected_revision=initial.revision),
        store.save(conversation_id, (TodoPhase(name='Two'),), expected_revision=initial.revision),
        return_exceptions=True,
    )

    assert sum(isinstance(result, TodoState) for result in results) == 1
    assert sum(isinstance(result, TodoConflictError) for result in results) == 1


async def test_service_view_returns_state_saved_by_another_store_instance() -> None:
    state = InMemoryConversationStateStore()
    conversation_id = ConversationId.new()
    saved = await TodoService(store=StateBackedTodoStore(state)).apply(
        conversation_id, TodoArgs(op='init', phase='Plan', items=('One', 'Two'))
    )

    assert await TodoService(store=StateBackedTodoStore(state)).view(conversation_id) == saved


async def test_state_backed_store_rejects_invalid_stored_values() -> None:
    state = InMemoryConversationStateStore()
    conversation_id = ConversationId.new()
    await state.save(conversation_id, 'ovid.todo', {'phases': 'invalid'}, expected_revision=None)

    with pytest.raises(TodoStoreError, match='invalid'):
        await StateBackedTodoStore(state).load(conversation_id)


async def test_state_backed_store_reports_backend_failures_as_store_errors(mocker: MockerFixture) -> None:
    state = cast(ConversationStateStore, mocker.Mock(spec=ConversationStateStore))
    state.load.side_effect = PersistenceError('database secret')
    state.save.side_effect = PersistenceError('database secret')
    store = StateBackedTodoStore(state)
    conversation_id = ConversationId.new()

    with pytest.raises(TodoStoreError, match='could not be loaded') as load_error:
        await store.load(conversation_id)
    with pytest.raises(TodoStoreError, match='could not be saved') as save_error:
        await store.save(conversation_id, (), expected_revision=None)

    assert 'secret' not in f'{load_error.value} {save_error.value}'

    state.save.side_effect = PersistenceConflictError('backend conflict')
    with pytest.raises(TodoConflictError, match='changed'):
        await store.save(conversation_id, (), expected_revision='stale')
