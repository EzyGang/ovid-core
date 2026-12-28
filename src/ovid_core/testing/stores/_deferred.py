from ovid_core.persistence import ConversationStore, DeferredToolRequestStore
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.testing.stores._samples import build_prompt, build_requests
from ovid_core.testing.stores._suite import StoreSuite, expect, require_protocol


class DeferredCases(StoreSuite[ConversationStore]):
    async def test_deferred_requests_stay_until_they_are_cleared(self) -> None:
        async with self._use_store() as opened:
            store = _require_deferred(opened)
            conversation_id, other = ConversationId.new(), ConversationId.new()
            await store.append(conversation_id, (build_prompt(conversation_id, 'one'),))
            await store.append(other, (build_prompt(other, 'one'),))

            expect(await store.load_deferred_requests(conversation_id), None, 'A new conversation waits for no answer.')
            await store.save_deferred_requests(conversation_id, build_requests('call-1'))
            await store.save_deferred_requests(conversation_id, build_requests('call-2'))
            await store.append(conversation_id, (build_prompt(conversation_id, 'partial'),))

            expect(
                await store.load_deferred_requests(conversation_id),
                build_requests('call-2'),
                'The last saved record stays pending when messages follow it.',
            )
            expect(await store.load_deferred_requests(other), None, 'A record belongs to one conversation.')
            await store.clear_deferred_requests(conversation_id)
            await store.clear_deferred_requests(conversation_id)
            expect(await store.load_deferred_requests(conversation_id), None, 'A cleared record does not return.')

    async def test_deferred_requests_survive_a_restart(self) -> None:
        self._require_durable()
        conversation_id = ConversationId.new()
        async with self._use_store() as opened:
            store = _require_deferred(opened)
            await store.append(conversation_id, (build_prompt(conversation_id, 'one'),))
            await store.save_deferred_requests(conversation_id, build_requests('call-1'))

        async with self._use_store() as opened:
            expect(
                await _require_deferred(opened).load_deferred_requests(conversation_id),
                build_requests('call-1'),
                'The record is durable when save_deferred_requests returns.',
            )


def _require_deferred(store: ConversationStore) -> DeferredToolRequestStore:
    return require_protocol(
        store, DeferredToolRequestStore, missing='a run that waits for an approval or an answer cannot continue.'
    )
