from ovid_core.compaction.pruning import PrunedResult, PrunedResultStore
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.testing.stores._suite import StoreSuite, expect


class PrunedResultStoreSuite(StoreSuite[PrunedResultStore]):
    """The contract of a `PrunedResultStore`."""

    async def test_the_first_original_of_a_call_stays(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()
            first, other = _build_result('call-1', {'lines': [1, '✓']}), _build_result('call/2', 'text')
            expect(await store.get(conversation_id, 'call-1'), None, 'An unknown call has no original.')

            await store.put(conversation_id, first)
            await store.put(conversation_id, _build_result('call-1', 'second'))
            await store.put(conversation_id, other)

            expect(await store.get(conversation_id, 'call-1'), first, 'A later put does not change an original.')
            expect(await store.get(conversation_id, 'call/2'), other, 'Each call has its own original.')
            expect(await store.get(ConversationId.new(), 'call-1'), None, 'An original belongs to one conversation.')

    async def test_an_original_survives_a_restart(self) -> None:
        self._require_durable()
        conversation_id = ConversationId.new()
        async with self._use_store() as store:
            await store.put(conversation_id, _build_result('call-1', 'text'))

        async with self._use_store() as store:
            kept = await store.get(conversation_id, 'call-1')
            expect(kept, _build_result('call-1', 'text'), 'An original is durable when put returns.')


def _build_result(tool_call_id: str, content: str | dict[str, list[int | str]]) -> PrunedResult:
    return PrunedResult.model_validate(
        {'tool_call_id': tool_call_id, 'tool_name': 'read', 'content': content, 'metadata': {'path': 'a.py'}}
    )
