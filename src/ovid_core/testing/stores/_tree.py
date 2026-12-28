from ovid_core.errors import PersistenceError
from ovid_core.journal import StepCommittedEntry
from ovid_core.persistence import (
    ContextEntry,
    ConversationJournalStore,
    ConversationStore,
    ConversationTreeStore,
    DeferredToolRequestStore,
    ForkOrigin,
)
from ovid_core.recovery import count_restarts
from ovid_core.runtime.identifiers import ConversationId, EntryId
from ovid_core.testing.stores._samples import append_run, build_prompt, build_reply, build_requests
from ovid_core.testing.stores._suite import StoreSuite, expect, expect_error, require_protocol


class TreeCases(StoreSuite[ConversationStore]):
    async def test_a_branch_adds_a_second_child_and_keeps_the_first(self) -> None:
        async with self._use_store() as opened:
            store = _require_tree(opened)
            conversation_id = ConversationId.new()
            one, two, three = (build_prompt(conversation_id, text) for text in ('one', 'two', 'three'))
            a, b, c = (build_reply(conversation_id, text) for text in 'abc')
            await store.append(conversation_id, (one, a))
            await store.append(conversation_id, (two, b))
            branch_point = (await store.load_tree(conversation_id)).entries[1].id

            await store.move_leaf(conversation_id, branch_point)
            expect(await store.load(conversation_id), (one, a), 'load returns the path to the leaf.')
            await store.append(conversation_id, (three, c))
            tree = await store.load_tree(conversation_id)

            children = [entry.id for entry in tree.entries if entry.parent_id == branch_point]
            expect(len(children), 2, 'append adds a child of the leaf and keeps the other branch.')
            expect(await store.load(conversation_id), (one, a, three, c), 'load returns the path to the leaf.')
            await store.move_leaf(conversation_id, None)
            await store.append(conversation_id, (one,))
            expect(await store.load(conversation_id), (one,), 'A message after a move to no leaf is a new root.')

    async def test_a_commit_adds_a_context_leaf_only_for_a_different_history(self) -> None:
        async with self._use_store() as opened:
            store = _require_tree(opened)
            conversation_id = ConversationId.new()
            first = (build_prompt(conversation_id, 'one'), build_reply(conversation_id, 'a'))
            second, summary = build_prompt(conversation_id, 'two'), build_prompt(conversation_id, 'summary')
            await store.commit(conversation_id, first, first)
            before = (await store.load_tree(conversation_id)).leaf_id

            await store.commit(conversation_id, (second,), (summary, second))
            tree = await store.load_tree(conversation_id)

            kinds = [entry.kind for entry in tree.entries]
            rule = 'commit adds one entry for each message, and a context entry only for a different history.'
            expect(kinds, ['message', 'message', 'message', 'context'], rule)
            expect(tree.leaf_id, tree.entries[-1].id, 'The context entry is the new leaf.')
            await store.move_leaf(conversation_id, before)
            expect(await store.load(conversation_id), first, 'A context entry does not change the earlier path.')

    async def test_a_fork_copies_the_path_and_leaves_the_source_unchanged(self) -> None:
        async with self._use_store() as opened:
            store = _require_tree(opened)
            source, forked, empty = ConversationId.new(), ConversationId.new(), ConversationId.new()
            run = (build_prompt(source, 'one'), build_reply(source, 'a'))
            await store.commit(source, run, (build_prompt(source, 'summary'),))
            await store.append(source, (build_prompt(source, 'two'), build_reply(source, 'b')))
            before = await store.load_tree(source)
            target = before.entries[3].id

            await store.fork(source, target, new_conversation_id=forked)
            await store.fork(source, None, new_conversation_id=empty)
            tree = await store.load_tree(forked)

            expect(await store.load_tree(source), before, 'A fork does not change its source.')
            ids = [entry.id for entry in before.entries[:4]]
            expect([entry.id for entry in tree.entries], ids, 'A fork copies the path with the same entry IDs.')
            expect(tree.leaf_id, target, 'The leaf of a fork is the entry of the fork.')
            origin = ForkOrigin(conversation_id=source, entry_id=target)
            expect(tree.origin, origin, 'A fork names its source conversation and entry.')
            history = (build_prompt(forked, 'summary'), build_prompt(forked, 'two'))
            expect(await store.load(forked), history, 'Each copied message gets the ID of the new conversation.')
            [context] = [entry for entry in tree.entries if isinstance(entry, ContextEntry)]
            expect(context.history, history[:1], 'Each copied context gets the ID of the new conversation.')
            expect(await store.load(empty), (), 'A fork before the first entry is empty.')
            origin = ForkOrigin(conversation_id=source, entry_id=None)
            expect((await store.load_tree(empty)).origin, origin, 'A fork before the first entry names its source.')

    async def test_an_unknown_entry_is_an_error_without_a_change(self) -> None:
        async with self._use_store() as opened:
            store = _require_tree(opened)
            conversation_id, forked = ConversationId.new(), ConversationId.new()
            empty = await store.load_tree(conversation_id)
            expect((empty.leaf_id, empty.entries), (None, ()), 'An unknown conversation loads as an empty tree.')
            await store.append(conversation_id, (build_prompt(conversation_id, 'one'),))
            before = await store.load_tree(conversation_id)

            with expect_error(PersistenceError, 'move_leaf refuses an unknown entry.'):
                await store.move_leaf(conversation_id, EntryId.new())
            with expect_error(PersistenceError, 'fork refuses an unknown entry.'):
                await store.fork(conversation_id, EntryId.new(), new_conversation_id=forked)

            expect(await store.load_tree(conversation_id), before, 'A refused move or fork changes nothing.')
            expect(await store.load(forked), (), 'A refused fork creates no messages.')

    async def test_the_tree_survives_a_restart(self) -> None:
        self._require_durable()
        conversation_id, forked = ConversationId.new(), ConversationId.new()
        async with self._use_store() as opened:
            store = _require_tree(opened)
            texts = ('one', 'two', 'three')
            await store.append(conversation_id, tuple(build_prompt(conversation_id, text) for text in texts))
            leaf_id = (await store.load_tree(conversation_id)).entries[1].id
            await store.move_leaf(conversation_id, leaf_id)
            await store.fork(conversation_id, leaf_id, new_conversation_id=forked)
            before = await store.load_tree(conversation_id), await store.load_tree(forked)

        async with self._use_store() as opened:
            store = _require_tree(opened)
            after = await store.load_tree(conversation_id), await store.load_tree(forked)
            expect(after, before, 'The entries, the leaf and the fork are durable when the call returns.')

    async def test_deferred_requests_follow_the_leaf(self) -> None:
        async with self._use_store() as opened:
            store = _require_tree(opened)
            deferred = require_protocol(opened, DeferredToolRequestStore, missing='a branch has no pending calls.')
            conversation_id, forked, empty = ConversationId.new(), ConversationId.new(), ConversationId.new()
            await store.append(conversation_id, (build_prompt(conversation_id, 'one'),))
            branch_point = (await store.load_tree(conversation_id)).leaf_id
            await store.append(conversation_id, (build_prompt(conversation_id, 'A'),))
            await deferred.save_deferred_requests(conversation_id, build_requests('a1'))
            summary = build_prompt(conversation_id, 'summary')
            await store.commit(conversation_id, (build_reply(conversation_id, 'partial'),), (summary,))
            branch_a = (await store.load_tree(conversation_id)).leaf_id
            rule = 'A new child of a leaf with a record gets the same record.'
            expect(await deferred.load_deferred_requests(conversation_id), build_requests('a1'), rule)

            await store.fork(conversation_id, branch_a, new_conversation_id=forked)
            await store.fork(conversation_id, None, new_conversation_id=empty)
            await store.move_leaf(conversation_id, branch_point)
            await store.append(conversation_id, (build_prompt(conversation_id, 'B'),))
            rule = 'A record belongs to its branch.'
            expect(await deferred.load_deferred_requests(conversation_id), None, rule)
            await deferred.clear_deferred_requests(conversation_id)
            await store.move_leaf(conversation_id, branch_a)

            rule = 'A record survives a branch away and back.'
            expect(await deferred.load_deferred_requests(conversation_id), build_requests('a1'), rule)
            await deferred.clear_deferred_requests(conversation_id)
            expect(await deferred.load_deferred_requests(conversation_id), None, 'A cleared record does not return.')
            rule = 'A fork copies the record of its entry.'
            expect(await deferred.load_deferred_requests(forked), build_requests('a1'), rule)
            expect(await deferred.load_deferred_requests(empty), None, 'A fork copies no other record.')

    async def test_runs_of_an_abandoned_branch_are_off_the_path(self) -> None:
        async with self._use_store() as opened:
            store = _require_tree(opened)
            journal = require_protocol(opened, ConversationJournalStore, missing='a branch has no runs.')
            conversation_id, forked = ConversationId.new(), ConversationId.new()
            one, two, three = (build_prompt(conversation_id, text) for text in ('one', 'two', 'three'))
            first = await append_run(journal, conversation_id, one, outcome='completed')
            branch_point = (await store.load_tree(conversation_id)).leaf_id
            lost = await append_run(journal, conversation_id, two, outcome='lost')
            failed = await append_run(journal, conversation_id, three, outcome='failed')
            await journal.append_entries(conversation_id, (StepCommittedEntry(run_id=failed, messages=(two,)),))
            expect(count_restarts(await journal.load_journal(conversation_id)), 2, 'Each stopped run counts.')

            await store.move_leaf(conversation_id, branch_point)
            await store.fork(conversation_id, branch_point, new_conversation_id=forked)
            loaded = await journal.load_journal(conversation_id)

            on_path = {run.run_id: run.on_path for run in loaded.runs}
            rule = 'load_journal keeps each run and marks the runs of the other branches.'
            expect(on_path, {first: True, lost: False, failed: False}, rule)
            expect(loaded.messages, (one,), 'load_journal returns the path to the leaf.')
            expect(count_restarts(loaded), 0, 'A run of another branch does not count as a restart.')
            expect((await journal.load_journal(forked)).runs, (), 'A fork copies no run.')
            await store.move_leaf(conversation_id, None)
            await append_run(journal, conversation_id, one, outcome=None)
            on_path = [run.on_path for run in (await journal.load_journal(conversation_id)).runs]
            expect(on_path, [False, False, False, True], 'A run from the root is on its own path.')


def _require_tree(store: ConversationStore) -> ConversationTreeStore:
    return require_protocol(store, ConversationTreeStore, missing='a conversation has no branches and no forks.')
