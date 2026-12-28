from datetime import UTC, datetime

import pytest

from ovid_core.errors import PersistenceError
from ovid_core.journal import ConversationJournal, RunEndedEntry, RunStartedEntry, StepCommittedEntry
from ovid_core.persistence import ConversationLog, ConversationRecord, decode_record, encode_record
from ovid_core.runtime import ConversationId, RunId
from ovid_core.testing.stores._samples import build_requests
from tests.support.session_consumer import build_prompt


def _store(records: list[ConversationRecord]) -> list[ConversationRecord]:
    return [decode_record(encode_record(record)) for record in records]


def test_the_returned_records_build_the_same_state_again() -> None:
    conversation_id, run_id = ConversationId.new(), RunId.new()
    log = ConversationLog(conversation_id)
    first, second, summary = (build_prompt(text) for text in ('First.', 'Second.', 'Summary.'))
    started = RunStartedEntry(run_id=run_id, at=datetime.now(UTC))

    records = [
        *log.append_messages((first,)),
        *log.append_entries((started, StepCommittedEntry(run_id=run_id, messages=(second,)))),
        *log.set_pending(build_requests('c1')),
        *log.commit((), (summary,)),
        *log.append_entries((RunEndedEntry(run_id=run_id, outcome='deferred'),)),
    ]
    restored = ConversationLog(conversation_id, _store(records))

    assert restored.history == (summary,)
    assert (restored.tree, restored.pending) == (log.tree, build_requests('c1'))
    assert restored.build_journal() == log.build_journal()
    assert [(run.outcome, run.on_path) for run in restored.build_journal().runs] == [('deferred', True)]

    records.extend(restored.move_leaf(restored.tree.entries[0].id))
    moved = ConversationLog(conversation_id, _store(records))
    assert (moved.history, moved.pending) == ((first,), None)
    assert [run.on_path for run in moved.build_journal().runs] == [False]


def test_a_journal_from_entries_takes_the_messages_from_the_history_and_not_from_the_steps() -> None:
    run_id, message = RunId.new(), build_prompt('First.')
    started = RunStartedEntry(run_id=run_id, at=datetime.now(UTC))

    journal = ConversationJournal.from_entries(
        (message,), (started, StepCommittedEntry(run_id=run_id, messages=(message,)))
    )

    assert journal.messages == (message,)
    assert [run.outcome for run in journal.runs] == [None]


def test_an_unknown_record_is_a_persistence_error() -> None:
    with pytest.raises(PersistenceError, match='record is not valid') as error:
        decode_record('{"kind": "newer", "value": "private text"}')

    assert 'private text' not in str(error.value)
