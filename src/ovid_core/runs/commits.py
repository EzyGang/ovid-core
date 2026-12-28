import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, cast

from ovid_core.messages.models import is_same_committed_message
from ovid_core.persistence import ConversationHistoryStore, ConversationStore, DeferredToolRequestStore, RunJournal
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult
from ovid_core.sessions.hooks import RunEnd


type _RunEndSink = Callable[[ConversationId, RunEnd], Awaitable[None]]


class _CommitRecord(Protocol):
    commit: asyncio.Future[None] | None
    persisted: bool


async def _persist_result(
    store: ConversationStore | None,
    result: RunResult[Any] | DeferredRunResult,
    *,
    journal: RunJournal | None,
    ended: _RunEndSink | None,
    record: _CommitRecord | None = None,
) -> None:
    """Commit the messages first, then save or clear the pending calls, so a lost second write fails closed.

    The journal entry that ends the run is the last write. A cancellation after it does not stop the report of the end,
    so `record` receives the future of the report.
    """
    if store is None:
        return

    await _commit_messages(store, result, journal)
    if isinstance(store, DeferredToolRequestStore) and isinstance(result, DeferredRunResult):
        await store.save_deferred_requests(result.conversation_id, result.requests)
    elif isinstance(store, DeferredToolRequestStore):
        await store.clear_deferred_requests(result.conversation_id)
    outcome = 'deferred' if isinstance(result, DeferredRunResult) else 'completed'
    if journal is not None:
        await journal.end(outcome)
    if record is not None:
        record.persisted = True
    if ended is not None:
        report = asyncio.ensure_future(ended(result.conversation_id, RunEnd(run_id=result.run_id, outcome=outcome)))
        if record is not None:
            record.commit = report
        await asyncio.shield(report)


async def _persist_stopped_run(
    store: ConversationStore | None,
    partial: PartialRunResult | None,
    *,
    journal: RunJournal | None,
    ended: _RunEndSink | None,
    grace_seconds: float,
    record: _CommitRecord | None = None,
) -> None:
    """Commit the partial result, then report the end of the run. Both continue when the grace time is over.

    `record` receives the future of the whole work, and whether the commit ended in time.
    """
    commit = _start_commit(store, partial, journal=journal)
    if commit is None or partial is None:
        return

    end = RunEnd(run_id=partial.run_id, outcome=partial.outcome)
    report = (
        commit if ended is None else asyncio.ensure_future(_report_commit(commit, partial.conversation_id, end, ended))
    )
    if record is not None:
        record.commit = report
    persisted = await _wait_for_commit(commit, grace_seconds)
    if record is not None:
        record.persisted = persisted
    if persisted:
        await _wait_for_commit(report, grace_seconds)


async def _report_commit(
    commit: asyncio.Future[None], conversation_id: ConversationId, end: RunEnd, ended: _RunEndSink
) -> None:
    await asyncio.wait((commit,))
    if commit.exception() is None:
        await ended(conversation_id, end)


def _start_commit(
    store: ConversationStore | None,
    partial: PartialRunResult | None,
    *,
    journal: RunJournal | None,
) -> asyncio.Future[None] | None:
    """The pending deferred requests stay unchanged."""
    if store is None or partial is None:
        return None

    return asyncio.ensure_future(_commit_partial(store, partial, journal))


async def _commit_partial(store: ConversationStore, partial: PartialRunResult, journal: RunJournal | None) -> None:
    await _commit_messages(store, partial, journal)
    if journal is not None:
        await journal.end(partial.outcome)


async def _wait_for_commit(commit: asyncio.Future[None], timeout_seconds: float) -> bool:
    """A cancellation does not stop the wait. The commit keeps running after the timeout."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while not commit.done() and loop.time() < deadline:
        try:
            await asyncio.wait((commit,), timeout=deadline - loop.time())
        except asyncio.CancelledError:
            cast(asyncio.Task[Any], asyncio.current_task()).uncancel()

    return commit.done() and commit.exception() is None


async def _commit_messages(
    store: ConversationStore,
    record: RunResult[Any] | DeferredRunResult | PartialRunResult,
    journal: RunJournal | None,
) -> None:
    held = journal.messages if journal is not None else ()
    messages = tuple(
        message for message in record.messages if not any(is_same_committed_message(message, kept) for kept in held)
    )
    if isinstance(store, ConversationHistoryStore) and record.history:
        await store.commit(record.conversation_id, messages, record.history)
    else:
        await store.append(record.conversation_id, messages)
