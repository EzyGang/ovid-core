import asyncio
from collections.abc import Callable, Collection, Iterable
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from pydantic import PositiveInt

from ovid_core.child_runs.background_child import PREVIEW_CHARS, BackgroundChild
from ovid_core.child_runs.background_reports import BackgroundReports, ReportGroup
from ovid_core.child_runs.messages import ParentRelays
from ovid_core.child_runs.models import (
    BackgroundChildRecord,
    ChildMessageSent,
    ChildProfile,
    ChildRunResult,
    ChildRunStarted,
    ChildRunStore,
)
from ovid_core.child_runs.recovery import RecoveredChild, load_recovered_children
from ovid_core.child_runs.run import in_background_child
from ovid_core.errors import OvidCoreError, ToolExecutionError, UsageLimitError
from ovid_core.persistence import ConversationStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.relay import RelayConnection
from ovid_core.reports import ReportDelivery, ReportSink
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.base import ToolExecutionContext
from ovid_core.usage.tracking import UsageTracker


if TYPE_CHECKING:
    from ovid_core.server.event_hub import ServerEventHub


class BackgroundChildError(OvidCoreError):
    pass


class BackgroundChildRuns:
    """Create one instance for the life of the application, so a new agent generation keeps the running children."""

    def __init__(
        self,
        *,
        history_store: ConversationStore,
        store_for: Callable[[ConversationId], ChildRunStore],
        events: ServerEventHub,
        report: ReportSink | None = None,
        max_background: PositiveInt = 4,
        background_limits: AgentUsageLimits | None = None,
        shutdown_grace_seconds: float,
        sibling_wait_seconds: float = 1.0,
    ) -> None:
        self._history_store = history_store
        self._store_for = store_for
        self._reports = BackgroundReports(events=events, report=report, sibling_wait_seconds=sibling_wait_seconds)
        self._max_background = max_background
        self._limits = background_limits
        self._shutdown_grace_seconds = shutdown_grace_seconds
        self._children: dict[ConversationId, BackgroundChild[Any]] = {}
        self._recovered: dict[ConversationId, dict[ConversationId, RecoveredChild]] = {}
        self._trackers: dict[ConversationId, UsageTracker] = {}
        self._relays = ParentRelays()
        self._closed = False

    def bind_report(self, report: ReportSink) -> None:
        self._reports.report = report

    def is_active(self, child_conversation_id: ConversationId) -> bool:
        return self.get_active_child(child_conversation_id) is not None

    def get_active_child(self, child_conversation_id: ConversationId) -> BackgroundChild[Any] | None:
        child = self._children.get(child_conversation_id)
        return child if child is not None and child.active else None

    def get_parent_connection(self, parent_conversation_id: ConversationId) -> RelayConnection:
        return self._relays.get_parent_connection(parent_conversation_id)

    async def send_to_parent(self, child: BackgroundChild[Any], text: str) -> ReportDelivery:
        return await self._reports.send_message(child, text)

    def publish_message(self, message: ChildMessageSent) -> None:
        child = self._children[message.child_conversation_id]
        child.publish('child_run.message', message.model_copy(update={'text': child.redactor.redact(message.text)}))

    async def start[Deps](
        self,
        context: ToolExecutionContext[Deps],
        profile: ChildProfile[Deps],
        *,
        conversation_id: ConversationId,
        title: str | None,
        prompt: str,
        running: asyncio.Semaphore,
    ) -> ChildRunStarted:
        parent = context.run.conversation_id
        title = None if title is None else context.redactor.redact(title)
        tracker = self._admit(parent, profile)
        child = BackgroundChild(
            context,
            profile,
            store=self._store_for(parent),
            conversation_id=conversation_id,
            tracker=tracker,
            title=title,
            prompt=prompt,
            inbox=self._relays.open_inbox(parent, conversation_id, profile=profile.name),
            shutdown_grace_seconds=self._shutdown_grace_seconds,
            publish=self._reports.publish,
        )
        self._children[conversation_id] = child
        group = (context.run.run_id, context.run.run_step)
        self._reports.add(group, child)
        child.task = asyncio.create_task(self._run(child, running, group))
        started = ChildRunStarted(
            child_conversation_id=conversation_id,
            child_run_id=child.run.run_id,
            profile=profile.name,
            title=title,
            depth=1,
            prompt=context.redactor.redact(prompt)[:PREVIEW_CHARS],
            background=True,
        )
        await context.emit('child_run.started', started.model_dump(mode='json'))

        return started

    def _admit(self, parent: ConversationId, profile: ChildProfile[Any]) -> UsageTracker:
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

    async def _run(self, child: BackgroundChild[Any], running: asyncio.Semaphore, group: ReportGroup) -> None:
        in_background_child.set(True)
        await child.drive(running)
        if not self._closed:
            await self._reports.send(group, child)

    async def list_records(self, parent_conversation_id: ConversationId) -> tuple[BackgroundChildRecord, ...]:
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

    async def cancel(self, parent_conversation_id: ConversationId, child_conversation_id: ConversationId) -> bool:
        """Only a child of this process can be cancelled."""
        child = self._find_child(parent_conversation_id, child_conversation_id)

        return child is not None and await self._cancel((child,)) == 1

    async def cancel_all(self, parent_conversation_id: ConversationId) -> int:
        return await self._cancel(
            child for child in self._children.values() if child.parent_conversation_id == parent_conversation_id
        )

    async def cancel_for_profiles(self, profiles: Collection[ChildProfile[Any]], *, reason: str) -> int:
        return await self._cancel(self._get_children_of(profiles), reason=reason)

    async def wait_for_profiles(self, profiles: Collection[ChildProfile[Any]]) -> None:
        """A cancellation of this wait does not reach the children."""
        while tasks := [
            child.task for child in self._get_children_of(profiles) if child.task and not child.task.done()
        ]:
            await asyncio.wait(tasks)

    def _get_children_of(self, profiles: Collection[ChildProfile[Any]]) -> list[BackgroundChild[Any]]:
        """Two agent builds can have equal profiles, so only the identity tells whose children they are."""
        return [child for child in self._children.values() if any(child.run.profile is profile for profile in profiles)]

    async def _cancel(self, children: Iterable[BackgroundChild[Any]], *, reason: str | None = None) -> int:
        tasks: list[asyncio.Task[None]] = []
        for child in children:
            if child.active and child.task is not None:
                child.cancel_reason = reason
                child.task.cancel()
                tasks.append(child.task)
        await asyncio.gather(*tasks)

        return len(tasks)

    def answer(
        self, parent_conversation_id: ConversationId, child_conversation_id: ConversationId, *, approved: bool
    ) -> None:
        child = self._find_child(parent_conversation_id, child_conversation_id)
        # The child takes the answer in a later step of the event loop, so a second answer can find the first one.
        if child is None or child.answer is None or child.answer.done():
            raise BackgroundChildError(f'Background task {child_conversation_id} does not wait for an answer')

        child.answer.set_result(approved)

    def _find_child(self, parent: ConversationId, child_conversation_id: ConversationId) -> BackgroundChild[Any] | None:
        child = self._children.get(child_conversation_id)
        if child is not None and child.parent_conversation_id != parent:
            raise BackgroundChildError(f'Unknown background task {child_conversation_id}')

        return child

    async def aclose(self) -> None:
        """Partial commits of the cancelled children get only the grace time."""
        self._closed = True
        self._reports.close()
        with suppress(TimeoutError):
            async with asyncio.timeout(self._shutdown_grace_seconds):
                await self._cancel(self._children.values())
