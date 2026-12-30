import asyncio
from abc import abstractmethod

from ovid_core.models import BaseModel
from ovid_core.oauth.store import ConditionalDeleteTokenStore, TokenStore
from ovid_core.testing.stores._suite import StoreSuite, expect, require_protocol


class TokenStoreSuite[Tokens: BaseModel](StoreSuite[TokenStore[Tokens]]):
    """The contract of a `TokenStore`. A durable store must also let two instances open the same data."""

    @abstractmethod
    def build_tokens(self, label: str) -> Tokens:
        """Return equal tokens for the same label, and different tokens for another label."""

    async def test_the_last_saved_tokens_load_until_a_delete(self) -> None:
        async with self._use_store() as store:
            expect(await store.load(), None, 'A new store has no tokens.')
            for label in ('first', 'second'):
                await store.save(self.build_tokens(label))
                expect(await store.load(), self.build_tokens(label), 'load returns the last saved tokens.')
                snapshot = await store.load_snapshot()
                expect(snapshot.tokens, self.build_tokens(label), 'load_snapshot returns the same tokens as load.')

            await store.delete()
            expect(await store.load(), None, 'delete removes the tokens.')

    async def test_a_late_refresh_does_not_replace_a_newer_login_or_a_sign_out(self) -> None:
        async with self._use_store() as store:
            late, current = self.build_tokens('late'), self.build_tokens('current')
            seen = [(await store.load_snapshot()).revision]

            async def expect_refusal(rule: str) -> None:
                before = await store.load_snapshot()
                for revision in seen:
                    expect(await store.compare_and_swap(revision, late), False, rule)
                expect(await store.load_snapshot(), before, 'A refused swap changes nothing.')
                seen.append(before.revision)

            await store.save(current)
            await expect_refusal('A swap with the revision before a save is refused.')
            await store.delete()
            await expect_refusal('A swap with the revision before a delete is refused.')
            await store.delete()
            await expect_refusal('A delete without tokens also makes the earlier revisions old.')

            expect(await store.compare_and_swap(seen[-1], current), True, 'A swap with the current revision works.')
            expect(await store.load(), current, 'A swap stores its tokens.')
            await expect_refusal('A swap with the revision before a swap is refused.')
            expect(seen, sorted(set(seen)), 'The revision grows with each change.')

    async def test_a_conditional_delete_removes_only_the_expected_revision(self) -> None:
        async with self._use_store() as store:
            conditional = require_protocol(
                store, ConditionalDeleteTokenStore, missing='a login that the provider ended stays in the store'
            )
            old = (await store.load_snapshot()).revision
            await store.save(self.build_tokens('current'))
            current = await store.load_snapshot()

            expect(await conditional.compare_and_delete(old), False, 'A delete with an old revision is refused.')
            expect(await store.load_snapshot(), current, 'A refused delete changes nothing.')
            expect(await conditional.compare_and_delete(current.revision), True, 'The current revision is deleted.')
            deleted = await store.load_snapshot()
            expect(deleted.tokens, None, 'compare_and_delete removes the tokens.')
            expect(deleted.revision > current.revision, True, 'A delete with the current revision makes it old.')

    async def test_one_of_two_swaps_at_the_same_time_wins(self) -> None:
        async with self._use_store() as store:
            await self._expect_one_winner(store, store)

    async def test_two_open_stores_share_the_tokens(self) -> None:
        self._require_durable()
        async with self._use_store() as first, self._use_store() as second:
            await self._expect_one_winner(first, second)

    async def test_the_tokens_survive_a_restart(self) -> None:
        self._require_durable()
        async with self._use_store() as store:
            await store.save(self.build_tokens('first'))
            before = await store.load_snapshot()

        async with self._use_store() as store:
            expect(await store.load_snapshot(), before, 'The tokens and the revision are durable when save returns.')

    async def _expect_one_winner(self, first: TokenStore[Tokens], second: TokenStore[Tokens]) -> None:
        revision = (await first.load_snapshot()).revision
        candidates = [self.build_tokens('one'), self.build_tokens('two')]

        won = await asyncio.gather(
            first.compare_and_swap(revision, candidates[0]), second.compare_and_swap(revision, candidates[1])
        )

        expect(sorted(won), [False, True], 'One of two swaps with the same revision wins.')
        expect(await second.load(), candidates[won.index(True)], 'The tokens of the winner stay.')
