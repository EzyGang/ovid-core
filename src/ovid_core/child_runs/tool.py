import asyncio
from collections.abc import Callable
from contextvars import ContextVar
from time import monotonic
from typing import Any
from uuid import UUID, uuid5

from ovid_core.child_runs.approvals import answered, approval_required, stored_answers
from ovid_core.child_runs.models import (
    ChildProfile,
    ChildRunFinished,
    ChildRunMetadata,
    ChildRunOutcome,
    ChildRunResult,
    ChildRunStarted,
    ChildRunStore,
    TaskArgs,
)
from ovid_core.errors import ToolRetryError, UsageLimitError
from ovid_core.runs import RunCoordinator
from ovid_core.runtime.events import (
    ModelRequestStartedEvent,
    ProviderRetryEvent,
    TextDeltaEvent,
    ToolCallEvent,
    ToolDeferredEvent,
    ToolResultEvent,
    UsageUpdateEvent,
)
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import DeferredRunResult
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.deferred import DeferredToolRequests, DeferredToolResume
from ovid_core.tools.models import ToolEffect
from ovid_core.usage.tracking import UsageTracker


# The task tool of a child run sees the depth of that child, because the child runs in the task of the tool call.
child_depth: ContextVar[int] = ContextVar('child_depth', default=0)

# The server default. The coordinator commits the partial result of a stopped child within this time.
_SHUTDOWN_GRACE_SECONDS = 10.0
_PREVIEW_CHARS = 4_096
_FORWARDED = (ToolCallEvent, ToolResultEvent, ToolDeferredEvent, UsageUpdateEvent, ProviderRetryEvent)


class _ChildRun[Deps]:
    def __init__(
        self,
        context: ToolExecutionContext[Deps],
        profile: ChildProfile[Deps],
        *,
        store: ChildRunStore,
        conversation_id: ConversationId,
    ) -> None:
        self.context = context
        self.profile = profile
        self.store = store
        self.conversation_id = conversation_id
        # A child never resumes an interrupted run, so the coordinator never checks the restart limit.
        self.coordinator = RunCoordinator(
            self.store, shutdown_grace_seconds=_SHUTDOWN_GRACE_SECONDS, resume_restart_limit=1
        )
        self.tracker = UsageTracker(limits=profile.limits)
        self.run_id = RunId.new()
        self.text: list[str] = []

    async def stream(self, prompt: str | None, resume: DeferredToolResume | None) -> DeferredToolRequests | str:
        context = self.context
        async with self.coordinator.stream(
            self.profile.agent,
            prompt,
            resume=resume,
            deps=context.run.deps,
            conversation_id=self.conversation_id,
            run_id=self.run_id,
            usage_tracker=self.tracker,
            client_request_id=None,
            pending=None,
        ) as stream:
            async for event in stream:
                if isinstance(event, ModelRequestStartedEvent):
                    self.text.clear()
                elif isinstance(event, TextDeltaEvent):
                    self.text.append(event.content)
                elif isinstance(event, _FORWARDED):
                    await context.emit('child_run.event', event.model_dump(mode='json'))
            result = stream.result

        return result.requests if isinstance(result, DeferredRunResult) else result.output


class TaskTool[Deps](BaseTool[Deps, TaskArgs, ChildRunResult]):
    id = 'task'
    description = 'Give a self-contained task to a child agent, and receive its final answer.'
    args_type = TaskArgs
    result_type = ChildRunResult
    effect = ToolEffect(kind='external', replay='unsafe')

    def __init__(
        self,
        *,
        profiles: tuple[ChildProfile[Deps], ...],
        store_for: Callable[[ConversationId], ChildRunStore],
        max_running: int,
    ) -> None:
        self.profiles = {profile.name: profile for profile in profiles}
        self.store_for = store_for
        self.timeout_seconds = max(profile.timeout_seconds for profile in profiles) + _SHUTDOWN_GRACE_SECONDS
        self._running = asyncio.Semaphore(max_running)

    async def execute(self, context: ToolExecutionContext[Deps], arguments: TaskArgs) -> ChildRunResult:
        profile = self.profiles.get(arguments.profile)
        if profile is None:
            raise ToolRetryError(f'Unknown profile {arguments.profile!r}. Use one of: {", ".join(self.profiles)}')

        store = self.store_for(context.run.conversation_id)
        conversation_id = await _conversation_id(store, context, arguments.resume)
        child = _ChildRun(context, profile, store=store, conversation_id=conversation_id)
        depth = child_depth.get() + 1
        started = ChildRunStarted(
            child_conversation_id=child.conversation_id,
            child_run_id=child.run_id,
            profile=profile.name,
            depth=depth,
            prompt=arguments.prompt[:_PREVIEW_CHARS],
        )
        await context.emit('child_run.started', started.model_dump(mode='json'))

        began = monotonic()
        token = child_depth.set(depth)
        try:
            outcome, output = await self._finished(child, arguments.prompt)
        finally:
            child_depth.reset(token)

        duration_ms = round((monotonic() - began) * 1_000)
        usage = child.tracker.usage
        finished = ChildRunFinished(
            outcome=outcome, usage=usage, duration_ms=duration_ms, output=output[:_PREVIEW_CHARS]
        )
        await context.emit('child_run.finished', finished.model_dump(mode='json'))
        metadata = ChildRunMetadata(
            child_conversation_id=child.conversation_id,
            child_run_id=child.run_id,
            profile=profile.name,
            outcome=outcome,
            usage=usage,
            duration_ms=duration_ms,
        )

        return ChildRunResult(content=output, metadata=metadata.model_dump(mode='json'))

    async def _finished(self, child: _ChildRun[Deps], prompt: str) -> tuple[ChildRunOutcome, str]:
        try:
            async with self._running, asyncio.timeout(child.profile.timeout_seconds):
                ended = await _completed(child, prompt)
        except TimeoutError:
            return 'timeout', ''.join(child.text)
        except UsageLimitError as error:
            return 'budget', str(error)
        except Exception as error:
            return 'failed', str(error) or type(error).__name__
        if isinstance(ended, DeferredToolRequests):
            raise approval_required(ended, conversation_id=child.conversation_id, profile=child.profile.name)

        return 'completed', ended


async def _conversation_id(
    store: ChildRunStore, context: ToolExecutionContext[Any], resume: str | None
) -> ConversationId:
    if resume is None:
        return ConversationId(root=uuid5(context.run.conversation_id.root, context.tool_call_id))

    try:
        conversation_id = ConversationId(root=UUID(resume))
    except ValueError as error:
        raise ToolRetryError(f'Unknown child conversation {resume!r}') from error
    if not (await store.load_journal(conversation_id)).runs:
        raise ToolRetryError(f'Unknown child conversation {resume!r}')

    return conversation_id


async def _completed[Deps](child: _ChildRun[Deps], prompt: str) -> DeferredToolRequests | str:
    """A child pending call that only the application could answer gets a failed answer at once."""
    approved = child.context.approved
    resume = await stored_answers(child.store, child.conversation_id, approved=approved)
    ended = await child.stream(None if approved and resume is not None else prompt, resume)
    while isinstance(ended, DeferredToolRequests) and all(call.kind != 'approval' for call in ended.calls):
        child.run_id = RunId.new()
        ended = await child.stream(None, answered(ended, approved=False))

    return ended
