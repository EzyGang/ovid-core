import asyncio
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from typing import Any, cast

from ovid_core.agent_runtime import AgentStream, PendingContent
from ovid_core.child_runs.models import ChildReportDelivery
from ovid_core.errors import RunNotActiveError
from ovid_core.messages.content import UserContent
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.server.contracts import AuthorizationResult
from ovid_core.server.errors import _ConversationBusyError
from ovid_core.server.models import RunSteerRequest, RunSteerResponse
from ovid_core.server.pending import _build_continued_prompt, _PendingQueues


class _ConnectionOwner:
    pass


@dataclass(frozen=True, slots=True)
class _PrincipalOwner:
    agent_id: str
    principal: str


@dataclass(slots=True)
class _ActiveRun:
    run_id: RunId
    agent_id: str
    done: asyncio.Future[None]
    owner: _ConnectionOwner | None = None
    authorization: AuthorizationResult | None = None
    conversation_id: ConversationId | None = None
    task: asyncio.Task[Any] | None = None
    stream: AgentStream[Any] | None = None
    pending: PendingContent | None = None
    cancelled: bool = False
    terminal: bool = False
    persisted: bool = False
    commit: asyncio.Future[None] | None = None


@dataclass(frozen=True, slots=True)
class _EndedRun:
    agent_id: str
    owner: _ConnectionOwner | None
    authorization: AuthorizationResult | None
    conversation_id: ConversationId


class _ActiveRuns:
    """Track active runs, and keep steering content for the conversations of recently ended runs.

    The record of ended runs keeps the last 1024 runs, and each conversation keeps at most 32 pending contents.
    """

    def __init__(self) -> None:
        self._runs: dict[RunId, _ActiveRun] = {}
        self._conversations: dict[ConversationId, RunId | None] = {}
        self._commits: set[asyncio.Future[None]] = set()
        self._ended: dict[RunId, _EndedRun] = {}
        self._pending = _PendingQueues()

    def start(
        self,
        agent_id: str,
        owner: _ConnectionOwner | None,
        tasks: asyncio.TaskGroup,
        execute: Callable[[_ActiveRun], Awaitable[None]],
    ) -> _ActiveRun:
        active = self._create(agent_id, owner)
        coroutine = self._execute(active, execute)

        try:
            task = tasks.create_task(coroutine, eager_start=True)
        except BaseException:
            coroutine.close()
            self._finish(active)
            raise
        task.add_done_callback(lambda _: self._finish(active))

        return active

    async def _execute(self, active: _ActiveRun, execute: Callable[[_ActiveRun], Awaitable[None]]) -> None:
        async with self._bind(active):
            await execute(active)

    @asynccontextmanager
    async def run(self, agent_id: str) -> AsyncGenerator[_ActiveRun]:
        active = self._create(agent_id, None)
        async with self._bind(active):
            yield active

    @asynccontextmanager
    async def _bind(self, active: _ActiveRun) -> AsyncGenerator[None]:
        active.task = asyncio.current_task()
        try:
            yield
        finally:
            self._finish(active)

    def _create(self, agent_id: str, owner: _ConnectionOwner | None) -> _ActiveRun:
        active = _ActiveRun(RunId.new(), agent_id, asyncio.get_running_loop().create_future(), owner)
        self._runs[active.run_id] = active
        return active

    def admit(self, active: _ActiveRun, conversation_id: ConversationId) -> None:
        self._claim(conversation_id, active.run_id)
        active.conversation_id = conversation_id

    @contextmanager
    def hold(self, conversation_id: ConversationId) -> Generator[None]:
        """Admit the conversation without a run, so no run or other operation can use it until the hold ends."""
        self._claim(conversation_id, None)
        try:
            yield
        finally:
            del self._conversations[conversation_id]

    def _claim(self, conversation_id: ConversationId, run_id: RunId | None) -> None:
        if conversation_id in self._conversations:
            raise _ConversationBusyError(self._conversations[conversation_id])

        self._conversations[conversation_id] = run_id

    def drop_pending(self, conversation_id: ConversationId) -> None:
        self._pending.drop(conversation_id)

    def _finish(self, active: _ActiveRun) -> None:
        self._runs.pop(active.run_id, None)
        if active.conversation_id is not None:
            self._ended[active.run_id] = _EndedRun(
                active.agent_id, active.owner, active.authorization, active.conversation_id
            )
            if len(self._ended) > 1024:
                del self._ended[next(iter(self._ended))]
            self._pending.forget_sent(active.conversation_id, active.pending)
            self._release(active.conversation_id, active.commit)
            active.conversation_id = None
        if not active.done.done():
            active.done.set_result(None)

    def _release(self, conversation_id: ConversationId, commit: asyncio.Future[None] | None) -> None:
        """Release the conversation, or keep it admitted until a partial commit that outlived its run ends."""
        if commit is None or commit.done():
            del self._conversations[conversation_id]
            return

        self._commits.add(commit)
        commit.add_done_callback(partial(self._release_committed, conversation_id))

    def _release_committed(self, conversation_id: ConversationId, commit: asyncio.Future[None]) -> None:
        self._commits.discard(commit)
        del self._conversations[conversation_id]

    def cancel(self, run_id: RunId, agent_id: str, principal: str) -> None:
        active = self._runs.get(run_id)
        if active is not None and _is_owner(_PrincipalOwner(agent_id, principal), active):
            self._cancel(active)

    def steer(
        self,
        run_id: RunId,
        request: RunSteerRequest,
        caller: _ConnectionOwner | _PrincipalOwner,
    ) -> RunSteerResponse:
        """Send the content to the stream of the run, or keep it for the next run of the conversation.

        An unknown run and a run of another owner get the same error, so a caller cannot find the runs of others.
        """
        active = self._runs.get(run_id)
        if active is not None and active.stream is not None and _is_owner(caller, active):
            send = active.stream.steer if request.mode == 'steer' else active.stream.follow_up
            with suppress(RunNotActiveError):
                return RunSteerResponse(enqueue_id=send(request.content), queued=False)

        run = active if active is not None and active.conversation_id is not None else self._ended.get(run_id)
        if run is None or run.conversation_id is None or not _is_owner(caller, run):
            raise RunNotActiveError('Run is not active')
        self._pending.add(run.conversation_id, request.content)

        return RunSteerResponse(enqueue_id=str(uuid.uuid7()), queued=True)

    def get_pending_content(self, active: _ActiveRun, conversation_id: ConversationId) -> PendingContent:
        """Give the run the queued content. The queue keeps it until the run sends it in a model request."""
        active.pending = self._pending.get_content(conversation_id)

        return active.pending

    def get_continued_prompt(
        self, active: _ActiveRun, conversation_id: ConversationId
    ) -> str | tuple[UserContent, ...]:
        """Give a `continue_pending` run the whole queue as its prompt. The run takes the queue when it starts."""
        return _build_continued_prompt(self.get_pending_content(active, conversation_id))

    async def follow_up_conversation(self, conversation_id: ConversationId, content: str) -> ChildReportDelivery:
        """Send the content to the active run of the conversation, or keep it for the next run of the conversation."""
        stream = next(
            (run.stream for run in self._runs.values() if run.conversation_id == conversation_id and run.stream),
            None,
        )
        if stream is not None:
            with suppress(RunNotActiveError):
                stream.follow_up(content)
                return 'delivered'

        return self._pending.add_report(conversation_id, content)

    async def cancel_owned(self, run_id: RunId, owner: _ConnectionOwner) -> None:
        active = self._runs.get(run_id)
        if active is not None and active.owner is owner and not active.terminal:
            self._cancel(active)
            await asyncio.shield(active.done)

    async def disconnect(self, active: _ActiveRun) -> None:
        if self._runs.get(active.run_id) is active:
            self._cancel(active, disconnected=True)
            await asyncio.shield(active.done)

    def _cancel(self, active: _ActiveRun, *, disconnected: bool = False) -> None:
        if disconnected or (not active.cancelled and not active.terminal):
            active.cancelled = True
            cast(asyncio.Task[Any], active.task).cancel()

    async def close(self) -> None:
        active_runs = tuple(self._runs.values())
        for active in active_runs:
            self._cancel(active)
        await asyncio.gather(*(asyncio.shield(active.done) for active in active_runs))


def _is_owner(caller: _ConnectionOwner | _PrincipalOwner, run: _ActiveRun | _EndedRun) -> bool:
    """A stdio run belongs to its connection. An HTTP run belongs to its agent and authorized principal."""
    if isinstance(caller, _ConnectionOwner):
        return run.owner is caller

    return (
        run.owner is None
        and run.agent_id == caller.agent_id
        and run.authorization is not None
        and run.authorization.principal == caller.principal
    )
