import asyncio
from unittest import SkipTest

from ovid_core.journal import JournalEntry, RunEndedEntry, ToolIntentEntry, ToolSettledEntry
from ovid_core.messages.models import ToolCallPart, ToolReturnPart
from ovid_core.persistence import ConversationJournalStore, ConversationStore
from ovid_core.recovery import close_orphaned_tool_calls
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.testing.stores._samples import NOW, append_run, build_prompt, build_reply, build_run
from ovid_core.testing.stores._suite import StoreSuite, expect, require_protocol
from ovid_core.tools.models import ToolEffect


class JournalCases(StoreSuite[ConversationStore]):
    async def crash_store(self, store: ConversationStore) -> None:
        """Drop the store as a killed process does, without the work of a clean close.

        The default skips the crash case. For a store that keeps nothing open between two calls, do nothing here.
        """
        raise SkipTest(f'{type(self).__name__} does not override crash_store, so no case stops a run in the middle')

    async def test_a_step_adds_its_messages_to_the_history(self) -> None:
        async with self._use_store() as opened:
            store = _require_journal(opened)
            conversation_id, run_id = ConversationId.new(), RunId.new()
            prompt, reply = build_prompt(conversation_id, 'one'), build_reply(conversation_id, 'a')

            await store.append_entries(conversation_id, build_run(run_id, (prompt,), None))
            [run] = (await store.load_journal(conversation_id)).runs
            expect((run.run_id, run.outcome), (run_id, None), 'A run without an end entry is open.')
            await store.append_entries(
                conversation_id,
                (*_build_tool_call(run_id), RunEndedEntry(run_id=run_id, outcome='completed')),
            )
            await store.commit(conversation_id, (reply,), (prompt, reply))
            journal = await store.load_journal(conversation_id)

            expect(await store.load(conversation_id), (prompt, reply), 'load returns the messages of the step commits.')
            expect(journal.messages, (prompt, reply), 'load_journal returns the same history as load.')
            expect([run.outcome for run in journal.runs], ['completed'], 'The end entry closes the run.')
            expect(
                [(call.tool_call_id, call.arguments, call.status, call.outcome) for call in journal.tool_calls],
                [('call-1', {'path': 'a.py'}, 'completed', 'success')],
                'A settle entry closes the tool call of its intent.',
            )

    async def test_the_entries_of_one_append_appear_together(self) -> None:
        async with self._use_store() as opened:
            store = _require_journal(opened)
            conversation_id = ConversationId.new()

            writing = asyncio.create_task(_append_complete_run(store, conversation_id))
            while not writing.done():
                await _expect_all_or_none(store, conversation_id)
                await asyncio.sleep(0)
            await writing

            expect(await _measure(store, conversation_id), (1, 1, 2), 'append_entries stores all entries.')

    async def test_a_cancelled_append_stores_all_entries_or_none(self) -> None:
        async with self._use_store() as opened:
            store = _require_journal(opened)
            for steps in range(6):
                conversation_id = ConversationId.new()
                writing = asyncio.create_task(_append_complete_run(store, conversation_id))
                for _ in range(steps):
                    await asyncio.sleep(0)
                writing.cancel()
                await asyncio.gather(writing, return_exceptions=True)

                await _expect_all_or_none(store, conversation_id)

    async def test_a_crash_between_two_steps_keeps_the_open_run_for_the_recovery(self) -> None:
        self._require_durable()
        conversation_id, run_id = ConversationId.new(), RunId.new()
        call = ToolCallPart(tool_name='write', arguments={'path': 'a.py'}, tool_call_id='call-1')
        messages = (build_prompt(conversation_id, 'one'), build_reply(conversation_id, call))
        crashed = await self.open_store()
        try:
            store = _require_journal(crashed)
            await store.append_entries(conversation_id, build_run(run_id, messages, None))
            await store.append_entries(conversation_id, _build_tool_call(run_id)[:1])
            await self.crash_store(crashed)
        except SkipTest:
            await self.close_store(crashed)
            raise

        async with self._use_store() as opened:
            store = _require_journal(opened)
            journal = await store.load_journal(conversation_id)
            expect(journal.messages, messages, 'Each step is durable when append_entries returns.')
            expect([run.outcome for run in journal.runs], [None], 'A crash leaves the run open.')
            expect([call.status for call in journal.tool_calls], ['started'], 'A crash leaves the tool call open.')

            await store.append_entries(conversation_id, close_orphaned_tool_calls(journal))
            recovered = await store.load_journal(conversation_id)
            [result] = [part for part in recovered.messages[-1].parts if isinstance(part, ToolReturnPart)]
            expect(result.outcome, 'interrupted', 'The recovery gives the open tool call a result.')
            expect([run.outcome for run in recovered.runs], ['lost'], 'The recovery closes the run.')


def _require_journal(store: ConversationStore) -> ConversationJournalStore:
    return require_protocol(
        store, ConversationJournalStore, missing='the steps of a run are lost when the process stops during the run.'
    )


def _build_tool_call(run_id: RunId) -> tuple[JournalEntry, ...]:
    return (
        ToolIntentEntry(
            run_id=run_id,
            tool_call_id='call-1',
            tool_name='write',
            arguments={'path': 'a.py'},
            effect=ToolEffect(kind='workspace_write'),
            started_at=NOW,
        ),
        ToolSettledEntry(run_id=run_id, tool_call_id='call-1', status='completed', outcome='success', ended_at=NOW),
    )


async def _append_complete_run(store: ConversationJournalStore, conversation_id: ConversationId) -> None:
    messages = (build_prompt(conversation_id, 'one'), build_reply(conversation_id, 'a'))
    await append_run(store, conversation_id, *messages, outcome='completed')


async def _measure(store: ConversationJournalStore, conversation_id: ConversationId) -> tuple[int, int, int]:
    """Count the runs, the ended runs and the messages."""
    journal = await store.load_journal(conversation_id)

    return len(journal.runs), sum(run.outcome is not None for run in journal.runs), len(journal.messages)


async def _expect_all_or_none(store: ConversationJournalStore, conversation_id: ConversationId) -> None:
    measured = await _measure(store, conversation_id)
    if measured != (0, 0, 0):
        expect(measured, (1, 1, 2), 'append_entries stores all entries of a call or none (runs, ended runs, messages).')
