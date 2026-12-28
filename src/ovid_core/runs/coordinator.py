import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from ovid_core.agent_runtime import AgentStream, OvidAgent, PendingContent
from ovid_core.messages.content import UserContent
from ovid_core.persistence import ConversationStore, RunJournal
from ovid_core.runs.commits import _CommitRecord, _persist_result, _persist_stopped_run, _RunEndSink
from ovid_core.runs.history import _open_history
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import PartialRunResult
from ovid_core.tools.deferred import DeferredToolResume, InterruptedRunResume
from ovid_core.usage.tracking import UsageTracker


class RunCoordinator:
    """The coordinator does not authorize, admit or limit runs."""

    def __init__(
        self, store: ConversationStore | None, *, shutdown_grace_seconds: float, resume_restart_limit: int
    ) -> None:
        self._store = store
        self._shutdown_grace_seconds = shutdown_grace_seconds
        self._resume_restart_limit = resume_restart_limit

    @asynccontextmanager
    async def stream[Deps, Output](
        self,
        agent: OvidAgent[Deps, Output],
        prompt: str | Sequence[UserContent] | None,
        *,
        resume: DeferredToolResume | InterruptedRunResume | None,
        deps: Deps,
        conversation_id: ConversationId,
        run_id: RunId | None,
        usage_tracker: UsageTracker | None,
        client_request_id: str | None,
        pending: PendingContent | None,
    ) -> AsyncGenerator[AgentStream[Output]]:
        """On an error or a cancellation, commit the partial result within the grace time, then raise the error."""
        opened = await _open_history(
            self._store,
            conversation_id,
            admitted=True,
            resume_limit=self._resume_restart_limit if isinstance(resume, InterruptedRunResume) else None,
            client_request_id=client_request_id,
        )
        run = agent.stream(
            prompt,
            resume=resume,
            deps=deps,
            messages=opened.messages,
            run_id=run_id,
            conversation_id=conversation_id,
            usage_tracker=usage_tracker,
            journal=opened.journal,
            pending=pending,
        )
        async with _stream_persisted(
            self._store, run, journal=opened.journal, shutdown_grace_seconds=self._shutdown_grace_seconds
        ) as stream:
            yield stream


@asynccontextmanager
async def _stream_persisted[Output](
    store: ConversationStore | None,
    run: AbstractAsyncContextManager[AgentStream[Output]],
    *,
    journal: RunJournal | None,
    shutdown_grace_seconds: float,
    stopped: Callable[[PartialRunResult | None, BaseException], PartialRunResult | None] = lambda partial, _: partial,
    ended: _RunEndSink | None = None,
    record: _CommitRecord | None = None,
) -> AsyncGenerator[AgentStream[Output]]:
    """`stopped` relabels the partial result from the error, `ended` hears of the stored end, and `record` receives the
    work that can outlive the run."""
    stream: AgentStream[Output] | None = None
    try:
        async with run as stream:
            yield stream
    except (Exception, asyncio.CancelledError) as error:
        await _persist_stopped_run(
            store,
            stopped(stream.get_partial() if stream is not None else None, error),
            journal=journal,
            ended=ended,
            grace_seconds=shutdown_grace_seconds,
            record=record,
        )
        raise

    await _persist_result(store, stream.result, journal=journal, ended=ended, record=record)
