import asyncio

from pydantic import JsonValue

from ovid_core.conversation_state import ConversationStateStore
from ovid_core.errors import PersistenceConflictError
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.testing.stores._suite import StoreSuite, expect, expect_error


class ConversationStateStoreSuite(StoreSuite[ConversationStateStore]):
    """The contract of a `ConversationStateStore`. A durable store must also let two instances open the same data."""

    async def test_a_value_belongs_to_one_conversation_and_namespace(self) -> None:
        async with self._use_store() as store:
            conversation_id, other = ConversationId.new(), ConversationId.new()
            expect(await store.load(conversation_id, 'acme.notes'), None, 'An absent value loads as None.')

            value: JsonValue = {'items': ['a', None, 1.5, '✓']}
            first = await store.save(conversation_id, 'acme.notes', value, expected_revision=None)
            empty = await store.save(conversation_id, 'acme.empty', None, expected_revision=None)
            loaded = await store.load(conversation_id, 'acme.notes')
            second = await store.save(conversation_id, 'acme.notes', 2, expected_revision=first)

            expect(loaded, (value, first), 'load returns the value and the revision of its save.')
            expect(first != second, True, 'Each save returns a new revision.')
            expect(await store.load(conversation_id, 'acme.notes'), (2, second), 'A save replaces the value.')
            expect(await store.load(conversation_id, 'acme.empty'), (None, empty), 'A stored null is not absent.')
            expect(await store.load(other, 'acme.notes'), None, 'A value belongs to one conversation.')

    async def test_a_save_with_another_revision_is_a_conflict(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()
            with expect_error(PersistenceConflictError, 'A revision without a value is a conflict.'):
                await store.save(conversation_id, 'acme.notes', 1, expected_revision='missing')
            first = await store.save(conversation_id, 'acme.notes', 1, expected_revision=None)
            second = await store.save(conversation_id, 'acme.notes', 2, expected_revision=first)

            with expect_error(PersistenceConflictError, 'An old revision is a conflict.'):
                await store.save(conversation_id, 'acme.notes', 3, expected_revision=first)
            with expect_error(PersistenceConflictError, 'No revision is a conflict when a value exists.'):
                await store.save(conversation_id, 'acme.notes', 3, expected_revision=None)
            expect(await store.load(conversation_id, 'acme.notes'), (2, second), 'A conflict changes nothing.')

    async def test_a_stored_value_does_not_change_with_the_object_of_the_caller(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()
            value: dict[str, JsonValue] = {'items': ['a']}
            revision = await store.save(conversation_id, 'acme.notes', value, expected_revision=None)
            value['items'] = 'changed'

            loaded = await store.load(conversation_id, 'acme.notes')
            expect(loaded, ({'items': ['a']}, revision), 'The store keeps its own copy of the value.')

    async def test_one_of_two_saves_at_the_same_time_wins(self) -> None:
        async with self._use_store() as store:
            await _expect_one_winner(store, store)

    async def test_two_open_stores_share_the_values(self) -> None:
        self._require_durable()
        async with self._use_store() as first, self._use_store() as second:
            await _expect_one_winner(first, second)


async def _expect_one_winner(first: ConversationStateStore, second: ConversationStateStore) -> None:
    conversation_id = ConversationId.new()
    initial = await first.save(conversation_id, 'acme.notes', 'initial', expected_revision=None)

    results = await asyncio.gather(
        first.save(conversation_id, 'acme.notes', 0, expected_revision=initial),
        second.save(conversation_id, 'acme.notes', 1, expected_revision=initial),
        return_exceptions=True,
    )

    conflicts = [isinstance(result, PersistenceConflictError) for result in results]
    expect(sorted(conflicts), [False, True], f'One save wins and the other is a conflict. Results: {results}.')
    winner = conflicts.index(False)
    expect(
        await second.load(conversation_id, 'acme.notes'), (winner, results[winner]), 'The value of the winner stays.'
    )
