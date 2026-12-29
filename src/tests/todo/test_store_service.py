import asyncio
from typing import cast

import pytest
from pytest_mock import MockerFixture

from ovid_core.runtime.identifiers import ConversationId
from ovid_core.todo.errors import TodoConflictError, TodoLimitError, TodoStoreError
from ovid_core.todo.models import TodoArgs, TodoItem, TodoLimits, TodoPhase, TodoState, TodoStatus
from ovid_core.todo.service import TodoService
from ovid_core.todo.store import InMemoryTodoStore, TodoStore


def create_store_double(mocker: MockerFixture) -> TodoStore:
    return cast(TodoStore, mocker.Mock(spec=TodoStore))


async def test_service_view_returns_empty_without_save_and_validates_loaded_limits(mocker: MockerFixture) -> None:
    store = create_store_double(mocker)
    store.load.return_value = None
    service = TodoService(store=store, limits=TodoLimits(max_tasks=1))
    conversation_id = ConversationId.new()

    empty = await service.view(conversation_id)

    assert empty == TodoState()
    store.load.assert_awaited_once_with(conversation_id)
    store.save.assert_not_called()

    store.load.reset_mock()
    store.load.return_value = TodoState(
        phases=(TodoPhase(name='Plan', tasks=(TodoItem(content='One'), TodoItem(content='Two'))),),
        revision='revision',
    )
    with pytest.raises(TodoLimitError, match='task limit'):
        await service.view(conversation_id)


async def test_service_checks_explicit_revision_and_never_retries_conflicts(mocker: MockerFixture) -> None:
    store = create_store_double(mocker)
    conversation_id = ConversationId.new()
    loaded = TodoState(phases=(TodoPhase(name='Plan'),), revision='current')
    store.load.return_value = loaded
    service = TodoService(store=store)

    with pytest.raises(TodoConflictError, match='operation was applied'):
        await service.apply(conversation_id, TodoArgs(op='rm'), expected_revision='stale')
    store.save.assert_not_called()

    store.save.side_effect = TodoConflictError('backend conflict')
    with pytest.raises(TodoConflictError, match='backend conflict'):
        await service.apply(conversation_id, TodoArgs(op='rm'), expected_revision='current')
    store.save.assert_awaited_once()
    assert store.load.await_count == 2


async def test_service_applies_concurrent_calls_of_one_conversation_in_order(mocker: MockerFixture) -> None:
    store = InMemoryTodoStore()
    load = store.load

    async def load_then_yield(conversation_id: ConversationId) -> TodoState | None:
        state = await load(conversation_id)
        await asyncio.sleep(0)
        return state

    mocker.patch.object(store, 'load', side_effect=load_then_yield)
    save = mocker.spy(store, 'save')
    service = TodoService(store=store)
    conversation_id = ConversationId.new()
    await service.apply(conversation_id, TodoArgs(op='init', phase='Plan', items=('One', 'Two', 'Three')))

    await asyncio.gather(
        *(service.apply(conversation_id, TodoArgs(op='done', task=task)) for task in ('One', 'Two', 'Three'))
    )

    state = await service.view(conversation_id)
    assert [task.status for task in state.phases[0].tasks] == [TodoStatus.COMPLETED] * 3
    assert save.await_count == 4


async def test_service_retries_a_conflict_without_caller_revision(mocker: MockerFixture) -> None:
    store = create_store_double(mocker)
    conversation_id = ConversationId.new()
    loaded = TodoState(phases=(TodoPhase(name='Plan'),), revision='current')
    committed = TodoState(revision='new')
    store.load.return_value = loaded
    store.save.side_effect = (TodoConflictError('backend conflict'), committed)
    service = TodoService(store=store)

    assert await service.apply(conversation_id, TodoArgs(op='rm')) is committed
    assert store.load.await_count == 2

    store.save.reset_mock()
    store.save.side_effect = TodoConflictError('backend conflict')
    with pytest.raises(TodoConflictError, match='backend conflict'):
        await service.apply(conversation_id, TodoArgs(op='rm'))
    assert store.save.await_count == 4


async def test_service_view_operation_never_saves_and_store_errors_propagate(mocker: MockerFixture) -> None:
    store = create_store_double(mocker)
    conversation_id = ConversationId.new()
    state = TodoState(revision='current')
    store.load.return_value = state
    service = TodoService(store=store)

    assert await service.apply(conversation_id, TodoArgs(op='view')) == state
    store.save.assert_not_called()

    store.load.side_effect = TodoStoreError('remote store unavailable')
    with pytest.raises(TodoStoreError, match='remote store unavailable'):
        await service.view(conversation_id)
