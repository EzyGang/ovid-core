from dataclasses import dataclass

from ovid_core.errors import NothingToResumeError, ResumeLimitError
from ovid_core.journal import ConversationJournal
from ovid_core.messages.models import AgentMessage, find_pending_tool_calls
from ovid_core.persistence import ConversationJournalStore, ConversationStore, DeferredToolRequestStore, RunJournal
from ovid_core.recovery import close_orphaned_tool_calls, count_restarts
from ovid_core.runs.errors import _DuplicateRequestError
from ovid_core.runtime.identifiers import ConversationId, RunId


@dataclass(frozen=True, slots=True)
class _OpenedHistory:
    messages: tuple[AgentMessage, ...] = ()
    journal: RunJournal | None = None
    lost_runs: tuple[RunId, ...] = ()


async def _open_history(
    store: ConversationStore | None,
    conversation_id: ConversationId,
    *,
    admitted: bool,
    resume_limit: int | None,
    client_request_id: str | None,
) -> _OpenedHistory:
    """Create the journal only for an admitted run of a store that has a journal.

    For an admitted run, the store first closes the runs that a stopped process left open.
    A run that is not admitted must not do this, because the open run of an active run is not lost.
    The client request ID check comes first, so a duplicate request wins over the resume checks.
    A resume request gives its restart limit. Its checks run before the recovery, which then keeps safe calls open.
    """
    if store is None:
        return _OpenedHistory()
    if not (admitted and isinstance(store, ConversationJournalStore)):
        messages = await store.load(conversation_id)
        if resume_limit is not None:
            await _check_resume(store, conversation_id, messages, restarts=0, limit=resume_limit)
        return _OpenedHistory(messages)

    journal = RunJournal(store=store, conversation_id=conversation_id, client_request_id=client_request_id)
    loaded = await store.load_journal(conversation_id)
    used = next((run for run in loaded.runs if client_request_id and run.client_request_id == client_request_id), None)
    if used is not None:
        raise _DuplicateRequestError(used.run_id, resumable=used.outcome not in ('completed', 'deferred'))
    if resume_limit is not None:
        await _check_resume(
            store, conversation_id, loaded.messages, restarts=count_restarts(loaded), limit=resume_limit
        )
    lost_runs = await _close_open_runs(store, conversation_id, loaded, replay_safe=resume_limit is not None)

    return _OpenedHistory(await store.load(conversation_id) if lost_runs else loaded.messages, journal, lost_runs)


async def _close_open_runs(
    store: ConversationJournalStore,
    conversation_id: ConversationId,
    loaded: ConversationJournal,
    *,
    replay_safe: bool,
) -> tuple[RunId, ...]:
    lost_runs = tuple(run.run_id for run in loaded.runs if run.outcome is None)
    if not lost_runs:
        return ()

    pending = (
        await store.load_deferred_requests(conversation_id) if isinstance(store, DeferredToolRequestStore) else None
    )
    await store.append_entries(conversation_id, close_orphaned_tool_calls(loaded, pending, replay_safe=replay_safe))

    return lost_runs


async def _check_resume(
    store: ConversationStore,
    conversation_id: ConversationId,
    messages: tuple[AgentMessage, ...],
    *,
    restarts: int,
    limit: int,
) -> None:
    if restarts >= limit:
        raise ResumeLimitError(restarts)

    record = (
        await store.load_deferred_requests(conversation_id) if isinstance(store, DeferredToolRequestStore) else None
    )
    pending = {call.tool_call_id for call in find_pending_tool_calls(messages)}
    if record is not None and any(call.tool_call_id in pending for call in record.calls):
        raise NothingToResumeError('The conversation has pending tool calls. Send answers for them.')
