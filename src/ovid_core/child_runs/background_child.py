import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic

from ovid_core.child_runs.approvals import answer_requests, build_child_approval
from ovid_core.child_runs.messages import ChildInbox
from ovid_core.child_runs.models import (
    BackgroundChildFinished,
    BackgroundChildRecord,
    BackgroundChildState,
    ChildProfile,
    ChildRecentCall,
    ChildRunMetadata,
    ChildRunProgress,
    ChildRunResult,
    ChildRunStore,
)
from ovid_core.child_runs.run import ChildRun
from ovid_core.journal import RunEndOutcome
from ovid_core.models import BaseModel
from ovid_core.runtime.events import AgentEvent, CapabilityEvent, ToolCallEvent, UsageUpdateEvent
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.tools.base import ToolExecutionContext
from ovid_core.tools.deferred import DeferredToolRequests, DeferredToolResume
from ovid_core.usage.tracking import UsageTracker


PREVIEW_CHARS = 4_096
_PROGRESS_SECONDS = 1.0
_PROMPT_CHARS = 200
_USER_DENIAL = 'The user denied this call.'


class BackgroundChild[Deps]:
    def __init__(
        self,
        context: ToolExecutionContext[Deps],
        profile: ChildProfile[Deps],
        *,
        store: ChildRunStore,
        conversation_id: ConversationId,
        tracker: UsageTracker,
        title: str | None,
        prompt: str,
        inbox: ChildInbox,
        shutdown_grace_seconds: float,
        publish: Callable[[CapabilityEvent], None],
        redact: Callable[[str], str],
    ) -> None:
        self.run = ChildRun(
            context.run.deps,
            profile,
            title=title,
            store=store,
            conversation_id=conversation_id,
            tracker=tracker,
            forward=self._observe,
            shutdown_grace_seconds=shutdown_grace_seconds,
            inbox=inbox,
        )
        self.inbox, self.unread_messages = inbox, 0
        self.parent_conversation_id = context.run.conversation_id
        self.parent_run_id = context.run.run_id
        self.tool_call_id = context.tool_call_id
        self.prompt = prompt
        self.state: BackgroundChildState = 'running'
        self.outcome: RunEndOutcome | None = None
        self.output, self.tool_calls, self.duration_ms = '', 0, 0
        self.last_tool: str | None = None
        self._recent_calls: list[ChildRecentCall] = []
        self.started_at = datetime.now(UTC)
        self.ended_at: datetime | None = None
        self.answer: asyncio.Future[bool] | None = None
        self.task: asyncio.Task[None] | None = None
        self.cancel_reason: str | None = None
        self.ended = asyncio.Event()
        self._publish, self._redact = publish, redact
        self._sequence, self._running_seconds = 0, 0.0
        self._progress_at = monotonic() - _PROGRESS_SECONDS
        self.child_conversation_id = conversation_id

    @property
    def active(self) -> bool:
        return self.state in ('running', 'deferred')

    async def drive(self, running: asyncio.Semaphore) -> None:
        began = monotonic()
        try:
            self.outcome, self.output = await self._run_to_outcome(running)
            if self.outcome == 'failed':
                self.output = self._redact(self.output)
        except asyncio.CancelledError:
            self.outcome, self.output = 'cancelled', ''.join(self.run.text)

        # A resume of this child can start when the state changes, so the address must be free before that.
        self.unread_messages = await self.inbox.close()
        self.state = self.outcome
        self.ended_at = datetime.now(UTC)
        self.duration_ms = round((monotonic() - began) * 1_000)
        finished = BackgroundChildFinished(
            outcome=self.outcome,
            usage=self.run.tracker.usage,
            duration_ms=self.duration_ms,
            output=self.output[:PREVIEW_CHARS],
            child_conversation_id=self.run.conversation_id,
            profile=self.run.profile.name,
            recent_calls=tuple(self._recent_calls),
            reason=self.cancel_reason,
        )
        self.publish('child_run.finished', finished)
        self.ended.set()

    async def _run_to_outcome(self, running: asyncio.Semaphore) -> tuple[RunEndOutcome, str]:
        prompt: str | None = self.prompt
        resume: DeferredToolResume | None = None
        while isinstance(
            ended := await self.run.resolve_outcome(self._run_segment(running, prompt, resume)), DeferredToolRequests
        ):
            prompt, resume = None, await self._wait_for_approval(ended)
            self.run.run_id = RunId.new()

        return ended

    async def _run_segment(
        self, running: asyncio.Semaphore, prompt: str | None, resume: DeferredToolResume | None
    ) -> DeferredToolRequests | str:
        async with running:
            began = monotonic()
            limit = self.run.profile.timeout_seconds
            try:
                async with asyncio.timeout(None if limit is None else limit - self._running_seconds):
                    return await self.run.run_until_approval(prompt, resume)
            finally:
                self._running_seconds += monotonic() - began

    async def _wait_for_approval(self, requests: DeferredToolRequests) -> DeferredToolResume:
        self.state = 'deferred'
        approval = build_child_approval(
            requests, conversation_id=self.run.conversation_id, profile=self.run.profile.name
        )
        self.publish('child_run.deferred', approval)
        self.answer = asyncio.get_running_loop().create_future()
        try:
            approved = await self.answer
        finally:
            self.answer = None
        self.state = 'running'

        return answer_requests(requests, approved=approved, denial=_USER_DENIAL)

    async def _observe(self, event: AgentEvent) -> None:
        if isinstance(event, UsageUpdateEvent) and not event.is_final:
            # The tool call or the end of the run follows at once, and the time limit would hide its progress.
            return

        # A resumed run sends the event of each answered call again.
        if isinstance(event, ToolCallEvent) and event.tool_call_id not in self.run.answered_calls:
            self.tool_calls += 1
            self.last_tool = event.tool_name
            self._recent_calls.append(ChildRecentCall.from_event(event, redact=self._redact))
        now = monotonic()
        if now - self._progress_at < _PROGRESS_SECONDS:
            return

        self._progress_at = now
        progress = ChildRunProgress(
            child_conversation_id=self.run.conversation_id,
            state=self.state,
            usage=self.run.tracker.usage,
            tool_calls=self.tool_calls,
            last_tool=self.last_tool,
            recent_calls=tuple(self._recent_calls),
        )
        self._recent_calls.clear()
        self.publish('child_run.progress', progress)

    def publish(self, event: str, payload: BaseModel) -> None:
        self._publish(
            CapabilityEvent(
                run_id=self.parent_run_id,
                conversation_id=self.parent_conversation_id,
                sequence=self._sequence,
                capability_id='child_runs',
                event=event,
                payload=payload.model_dump(mode='json'),
                tool_call_id=self.tool_call_id,
                tool_name='task',
            )
        )
        self._sequence += 1

    def record(self) -> BackgroundChildRecord:
        return BackgroundChildRecord(
            child_conversation_id=self.run.conversation_id,
            parent_conversation_id=self.parent_conversation_id,
            parent_run_id=self.parent_run_id,
            profile=self.run.profile.name,
            title=self.run.title,
            prompt=self.prompt[:_PROMPT_CHARS],
            state=self.state,
            usage=self.run.tracker.usage,
            tool_calls=self.tool_calls,
            last_tool=self.last_tool,
            started_at=self.started_at,
            ended_at=self.ended_at,
        )

    def get_result(self) -> ChildRunResult | None:
        if self.outcome is None:
            return None

        metadata = ChildRunMetadata(
            child_conversation_id=self.run.conversation_id,
            child_run_id=self.run.run_id,
            profile=self.run.profile.name,
            title=self.run.title,
            outcome=self.outcome,
            usage=self.run.tracker.usage,
            duration_ms=self.duration_ms,
            background=True,
        )

        return ChildRunResult(content=self.output, metadata=metadata.model_dump(mode='json'))

    def report(self) -> str:
        name = f'Background task {self.run.conversation_id} ({self.run.profile.name})'
        unread = (
            f' Messages from you that the task did not receive: {self.unread_messages}.' if self.unread_messages else ''
        )
        if self.state == 'cancelled':
            reason = f' {self.cancel_reason}' if self.cancel_reason else ''
            return f'{name} was cancelled.{reason}{unread}'

        tokens = self.run.tracker.usage.total_tokens
        rest = (
            f'\n\nThe output has {len(self.output)} characters. Call task_collect with this ID for the rest.'
            if len(self.output) > PREVIEW_CHARS
            else ''
        )

        return (
            f'{name} ended: {self.state} after '
            f'{self.duration_ms / 1_000:.1f} s and {tokens} tokens.{unread}\n\n{self.output[:PREVIEW_CHARS]}{rest}'
        )
