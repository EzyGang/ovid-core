import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from ovid_core.child_runs.background_child import BackgroundChild
from ovid_core.child_runs.models import ChildReportQueued
from ovid_core.reports import ReportDelivery, ReportSink
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.runtime.identifiers import ConversationId, RunId


if TYPE_CHECKING:
    from ovid_core.server.event_hub import ServerEventHub


type ReportGroup = tuple[RunId, int]


class BackgroundReports:
    """The parallel `task` calls of one model response share a run step, so the parent run ID and the step identify the
    children that report together."""

    def __init__(self, *, events: ServerEventHub, report: ReportSink | None, sibling_wait_seconds: float) -> None:
        self.report = report
        self._events = events
        self._sibling_wait_seconds = sibling_wait_seconds
        self._groups: dict[ReportGroup, list[BackgroundChild[Any]]] = {}
        self._held: dict[ReportGroup, list[BackgroundChild[Any]]] = {}
        self._waits: dict[ConversationId, asyncio.Task[None]] = {}
        self._queued: dict[ConversationId, BackgroundChild[Any]] = {}
        self._changed = asyncio.Event()

    def add(self, group: ReportGroup, child: BackgroundChild[Any]) -> None:
        self._groups.setdefault(group, []).append(child)

    def publish(self, event: CapabilityEvent) -> None:
        """Each change of a child state publishes an event, so the event also wakes the sibling waits."""
        self._events.publish(event)
        self._changed.set()

    async def send(self, group: ReportGroup, child: BackgroundChild[Any]) -> None:
        """A deferred sibling does not hold the report, because it waits for the user and not for work."""
        if self.report is None:
            return

        held = self._held.setdefault(group, [])
        held.append(child)
        if any(sibling.state == 'running' for sibling in self._groups[group]):
            return

        del self._held[group]
        parent = child.parent_conversation_id
        text = '\n\n'.join(ended.report() for ended in sorted(held, key=self._groups[group].index))
        if len(held) > 1:
            text = f'{len(held)} background tasks started together have ended.\n\n{text}'
        if await self.report(parent, text) != 'queued':
            return

        if any(ended.state != 'cancelled' for ended in held):
            self._queued[parent] = child
        self._start_wait(parent)

    async def send_message(self, child: BackgroundChild[Any], text: str) -> ReportDelivery:
        if self.report is None:
            return 'dropped'

        parent = child.parent_conversation_id
        delivery = await self.report(parent, text, urgent=True)
        if delivery == 'queued':
            self._queued[parent] = child
            self._start_wait(parent)

        return delivery

    def _start_wait(self, parent: ConversationId) -> None:
        if parent not in self._waits:
            self._waits[parent] = asyncio.create_task(self._wait_for_siblings(parent))

    async def _wait_for_siblings(self, parent: ConversationId) -> None:
        """Reports that queue close together start one automatic run, because only the end of the wait emits
        `child_run.report_queued`."""
        with suppress(TimeoutError):
            async with asyncio.timeout(self._sibling_wait_seconds):
                while any(
                    child.state == 'running' and child.parent_conversation_id == parent
                    for group in self._groups.values()
                    for child in group
                ):
                    self._changed.clear()
                    await self._changed.wait()

        del self._waits[parent]
        child = self._queued.pop(parent, None)
        if child is not None:
            child.publish(
                'child_run.report_queued', ChildReportQueued(child_conversation_id=child.child_conversation_id)
            )

    def close(self) -> None:
        for wait in self._waits.values():
            wait.cancel()
