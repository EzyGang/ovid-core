import asyncio
from typing import Any, cast

from ovid_core.messages.models import is_same_committed_message
from ovid_core.persistence import ConversationHistoryStore, ConversationStore, DeferredToolRequestStore, RunJournal
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult


async def _persist_result(
    store: ConversationStore | None,
    result: RunResult[Any] | DeferredRunResult,
    *,
    journal: RunJournal | None,
) -> None:
    """Commit the messages first, then save or clear the pending calls, so a lost second write fails closed.

    The journal entry that ends the run is the last write.
    """
    if store is None:
        return

    await _commit_messages(store, result, journal)
    if isinstance(store, DeferredToolRequestStore) and isinstance(result, DeferredRunResult):
        await store.save_deferred_requests(result.conversation_id, result.requests)
    elif isinstance(store, DeferredToolRequestStore):
        await store.clear_deferred_requests(result.conversation_id)
    if journal is not None:
        await journal.end('deferred' if isinstance(result, DeferredRunResult) else 'completed')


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


async def _wait_for_commit(commit: asyncio.Future[None] | None, timeout_seconds: float) -> bool:
    """A cancellation does not stop the wait. The commit keeps running after the timeout."""
    if commit is None:
        return False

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
