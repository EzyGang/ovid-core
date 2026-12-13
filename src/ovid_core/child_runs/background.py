import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from typing import Any

from pydantic import PositiveInt

from ovid_core.child_runs.background_child import PREVIEW_CHARS, BackgroundChild
from ovid_core.child_runs.models import (
    BackgroundChildRecord,
    ChildProfile,
    ChildReport,
    ChildReportQueued,
    ChildRunResult,
    ChildRunStarted,
    ChildRunStore,
)
from ovid_core.child_runs.recovery import RecoveredChild, load_recovered_children
from ovid_core.child_runs.run import in_background_child
from ovid_core.errors import OvidCoreError, ToolExecutionError, UsageLimitError
from ovid_core.persistence import ConversationStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.base import ToolExecutionContext
from ovid_core.usage.tracking import UsageTracker


class BackgroundChildError(OvidCoreError):
    pass


class BackgroundChildRuns:
    """Own the background children of an application, their records and their events.

    Create one instance for the life of the application, so a new agent generation keeps the running children.
    """

    def __init__(
        self,
        *,
        history_store: ConversationStore,
        store_for: Callable[[ConversationId], ChildRunStore],
        report: ChildReport | None = None,
        max_background: PositiveInt = 4,
        background_limits: AgentUsageLimits | None = None,
        shutdown_grace_seconds: float,
    ) -> None:
        self._history_store = history_store
        self._store_for = store_for
        self._report = report
        self._max_background = max_background
        self._limits = background_limits
        self._shutdown_grace_seconds = shutdown_grace_seconds
        self._children: dict[ConversationId, BackgroundChild[Any]] = {}
        self._recovered: dict[ConversationId, dict[ConversationId, RecoveredChild]] = {}
        self._trackers: dict[ConversationId, UsageTracker] = {}
        self._subscribers: set[asyncio.Queue[CapabilityEvent | None]] = set()
        self._closed = False

    def bind_report(self, report: ChildReport) -> None:
        self._report = report

    def subscribe(self) -> AsyncIterator[CapabilityEvent]:
        """Return the events from this call on. The iterator ends when the service closes."""
        queue: asyncio.Queue[CapabilityEvent | None] = asyncio.Queue()
        self._subscribers.add(queue)

        return self._stream_events(queue)

    async def _stream_events(self, queue: asyncio.Queue[CapabilityEvent | None]) -> AsyncIterator[CapabilityEvent]:
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            self._subscribers.discard(queue)

    def _publish(self, event: CapabilityEvent) -> None:
        for queue in self._subscribers:
            queue.put_nowait(event)

    def is_active(self, child_conversation_id: ConversationId) -> bool:
        child = self._children.get(child_conversation_id)
        return child is not None and child.active

    async def start[Deps](
        self,
        context: ToolExecutionContext[Deps],
        profile: ChildProfile[Deps],
        *,
        conversation_id: ConversationId,
        prompt: str,
        running: asyncio.Semaphore,
    ) -> ChildRunStarted:
        """Start the child in its own task, and announce it in the stream of the parent run."""
        parent = context.run.conversation_id
        child = BackgroundChild(
            context,
            profile,
            store=self._store_for(parent),
            conversation_id=conversation_id,
            tracker=self._admit(parent, profile),
            prompt=prompt,
            shutdown_grace_seconds=self._shutdown_grace_seconds,
            publish=self._publish,
        )
        self._children[conversation_id] = child
        child.task = asyncio.create_task(self._run(child, running))
        started = ChildRunStarted(
            child_conversation_id=conversation_id,
            child_run_id=child.run.run_id,
            profile=profile.name,
            depth=1,
            prompt=prompt[:PREVIEW_CHARS],
            background=True,
        )
        await context.emit('child_run.started', started.model_dump(mode='json'))

        return started

    def _admit(self, parent: ConversationId, profile: ChildProfile[Any]) -> UsageTracker:
        """Refuse a start above the limits, or return the child tracker.

        The child tracker keeps the profile limits, and it forwards each delta to the conversation tracker.
        """
        if self._closed:
            raise ToolExecutionError('Background tasks are closed.')
        active = sum(child.active for child in self._children.values() if child.parent_conversation_id == parent)
        if active >= self._max_background:
            raise ToolExecutionError(
                f'This conversation has {active} active background tasks, the limit. '
                'Collect or cancel a background task first.'
            )
        if self._limits is None:
            return UsageTracker(limits=profile.limits)
        if parent not in self._trackers:
            self._trackers[parent] = UsageTracker(limits=self._limits)
        shared = self._trackers[parent]
        try:
            shared.check_before_request()
        except UsageLimitError as error:
            raise ToolExecutionError(f'Background tasks of this conversation reached their limits: {error}') from error

        return UsageTracker(limits=profile.limits, on_update=lambda _, delta: shared.add(delta))

    async def _run(self, child: BackgroundChild[Any], running: asyncio.Semaphore) -> None:
        """A cancelled child sends a short report that starts no automatic run. `aclose` sends no reports."""
        in_background_child.set(True)
        await child.drive(running)
        if self._closed or self._report is None:
            return

        delivery = await self._report(child.parent_conversation_id, child.report())
        if delivery == 'queued' and child.state != 'cancelled':
            child.publish(
                'child_run.report_queued', ChildReportQueued(child_conversation_id=child.child_conversation_id)
            )

    async def list_records(self, parent_conversation_id: ConversationId) -> tuple[BackgroundChildRecord, ...]:
        """Return the children in start order. The first call for a conversation rebuilds the earlier children."""
        store = self._store_for(parent_conversation_id)

        return tuple(
            [
                child.record() if isinstance(child, BackgroundChild) else await child.record(store)
                for child in await self._list_known_children(parent_conversation_id)
            ]
        )

    async def collect(
        self,
        parent_conversation_id: ConversationId,
        child_conversation_id: ConversationId,
        *,
        wait_seconds: float = 0,
    ) -> ChildRunResult | None:
        """Return the output of an ended child, or `None` when the child does not end within `wait_seconds`."""
        known = await self._list_known_children(parent_conversation_id)
        child = next((child for child in known if child.child_conversation_id == child_conversation_id), None)
        if child is None:
            raise BackgroundChildError(f'Unknown background task {child_conversation_id}')
        if isinstance(child, RecoveredChild):
            return await child.get_result(self._store_for(parent_conversation_id))

        with suppress(TimeoutError):
            async with asyncio.timeout(wait_seconds):
                await child.ended.wait()

        return child.get_result()

    async def _list_known_children(self, parent: ConversationId) -> list[BackgroundChild[Any] | RecoveredChild]:
        if parent not in self._recovered:
            self._recovered[parent] = await load_recovered_children(self._history_store, parent)
        recovered = self._recovered[parent]
        started = [key for key, child in self._children.items() if child.parent_conversation_id == parent]

        return [self._children.get(key) or recovered[key] for key in dict.fromkeys((*recovered, *started))]

    async def cancel(self, child_conversation_id: ConversationId) -> bool:
        """Cancel an active child of this process, and wait until its partial commit ends."""
        child = self._children.get(child_conversation_id)
        if child is None or not child.active:
            return False

        await self._cancel((child,))
        return True

    async def cancel_all(self, parent_conversation_id: ConversationId) -> int:
        children = tuple(
            child
            for child in self._children.values()
            if child.parent_conversation_id == parent_conversation_id and child.active
        )
        await self._cancel(children)

        return len(children)

    async def _cancel(self, children: tuple[BackgroundChild[Any], ...]) -> None:
        tasks = [child.task for child in children if child.task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks)

    def answer(self, child_conversation_id: ConversationId, *, approved: bool) -> None:
        """Answer the whole batch of pending calls of a child that waits for an approval."""
        child = self._children.get(child_conversation_id)
        if child is None or child.answer is None:
            raise BackgroundChildError(f'Background task {child_conversation_id} does not wait for an answer')

        child.answer.set_result(approved)

    async def aclose(self) -> None:
        """Refuse new starts, cancel the children, and wait for their partial commits within the grace time."""
        self._closed = True
        children = tuple(child for child in self._children.values() if child.active)
        with suppress(TimeoutError):
            async with asyncio.timeout(self._shutdown_grace_seconds):
                await self._cancel(children)
        for queue in self._subscribers:
            queue.put_nowait(None)
