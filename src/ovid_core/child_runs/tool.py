import asyncio
from collections.abc import Callable
from time import monotonic
from typing import Any
from uuid import UUID, uuid5

from ovid_core.child_runs.approvals import (
    answer_requests,
    build_approval_required,
    has_shown_calls,
    load_pending_requests,
)
from ovid_core.child_runs.background import BackgroundChildRuns
from ovid_core.child_runs.models import (
    BackgroundTaskArgs,
    ChildProfile,
    ChildRunFinished,
    ChildRunMetadata,
    ChildRunOutcome,
    ChildRunResult,
    ChildRunStarted,
    ChildRunStore,
    TaskArgs,
)
from ovid_core.child_runs.run import ChildRun, child_depth
from ovid_core.errors import ToolExecutionError, ToolRetryError
from ovid_core.permissions.sessions import answering_conversation
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.access import CallAccess
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.deferred import DeferredToolRequests
from ovid_core.tools.models import ToolEffect
from ovid_core.usage.models import Usage
from ovid_core.usage.tracking import UsageTracker


# The server default. The coordinator commits the partial result of a stopped child within this time.
_SHUTDOWN_GRACE_SECONDS = 10.0
_PREVIEW_CHARS = 4_096


class TaskTool[Deps](BaseTool[Deps, TaskArgs, ChildRunResult]):
    id = 'task'
    description = 'Give a self-contained task to a child agent, and receive its final answer.'
    args_type = TaskArgs
    result_type = ChildRunResult
    effect = ToolEffect(kind='external', replay='unsafe')
    # The agent of the child checks each call that the child makes.
    access = CallAccess(complete=True)
    scriptable = False

    def __init__(
        self,
        *,
        profiles: tuple[ChildProfile[Deps], ...],
        store_for: Callable[[ConversationId], ChildRunStore],
        max_running: int,
        background: BackgroundChildRuns | None,
    ) -> None:
        self.profiles = {profile.name: profile for profile in profiles}
        self.store_for = store_for
        self.background = background
        if background is not None:
            self.args_type = BackgroundTaskArgs
        timeouts = [profile.timeout_seconds for profile in profiles if profile.timeout_seconds is not None]
        if len(timeouts) == len(profiles):
            self.timeout_seconds = max(timeouts) + _SHUTDOWN_GRACE_SECONDS
        self._running = asyncio.Semaphore(max_running)

    async def execute(self, context: ToolExecutionContext[Deps], arguments: TaskArgs) -> ChildRunResult:
        profile = self.profiles.get(arguments.profile)
        if profile is None:
            raise ToolRetryError(f'Unknown profile {arguments.profile!r}. Use one of: {", ".join(self.profiles)}')

        store = self.store_for(context.run.conversation_id)
        conversation_id = await _resolve_conversation_id(store, context, arguments.resume)
        background = self.background
        if background is not None and background.is_active(conversation_id):
            raise ToolExecutionError(f'Background task {conversation_id} is still active. Collect or cancel it first.')
        if background is not None and isinstance(arguments, BackgroundTaskArgs) and arguments.background:
            return await self._start(background, context, profile, conversation_id, arguments)

        tracker = UsageTracker(limits=profile.limits)
        child = ChildRun(
            context.run.deps,
            profile,
            title=arguments.title,
            store=store,
            conversation_id=conversation_id,
            tracker=tracker,
            forward=lambda event: context.emit('child_run.event', event.model_dump(mode='json')),
            shutdown_grace_seconds=_SHUTDOWN_GRACE_SECONDS,
        )
        return await self._run_foreground(context, child, arguments.prompt)

    async def _start(
        self,
        background: BackgroundChildRuns,
        context: ToolExecutionContext[Deps],
        profile: ChildProfile[Deps],
        conversation_id: ConversationId,
        arguments: TaskArgs,
    ) -> ChildRunResult:
        if child_depth.get():
            raise ToolExecutionError('A child run cannot start a background task.')

        started = await background.start(
            context,
            profile,
            conversation_id=conversation_id,
            title=arguments.title,
            prompt=arguments.prompt,
            running=self._running,
        )
        metadata = ChildRunMetadata(
            child_conversation_id=conversation_id,
            child_run_id=started.child_run_id,
            profile=profile.name,
            title=arguments.title,
            outcome='started',
            usage=Usage(),
            duration_ms=0,
            background=True,
        )

        return ChildRunResult(
            content=f'Started background task {conversation_id} ({profile.name}).',
            metadata=metadata.model_dump(mode='json'),
        )

    async def _run_foreground(
        self, context: ToolExecutionContext[Deps], child: ChildRun[Deps], prompt: str
    ) -> ChildRunResult:
        depth = child_depth.get() + 1
        started = ChildRunStarted(
            child_conversation_id=child.conversation_id,
            child_run_id=child.run_id,
            profile=child.profile.name,
            title=child.title,
            depth=depth,
            prompt=context.redactor.redact(prompt)[:_PREVIEW_CHARS],
        )
        await context.emit('child_run.started', started.model_dump(mode='json'))

        began = monotonic()
        depth_token = child_depth.set(depth)
        answering_token = answering_conversation.set(answering_conversation.get() or context.run.conversation_id)
        try:
            outcome, output = await self._run_to_finish(context, child, prompt)
        finally:
            answering_conversation.reset(answering_token)
            child_depth.reset(depth_token)
        output = context.redactor.redact(output)

        duration_ms = round((monotonic() - began) * 1_000)
        usage = child.tracker.usage
        finished = ChildRunFinished(
            outcome=outcome, usage=usage, duration_ms=duration_ms, output=output[:_PREVIEW_CHARS]
        )
        await context.emit('child_run.finished', finished.model_dump(mode='json'))
        metadata = ChildRunMetadata(
            child_conversation_id=child.conversation_id,
            child_run_id=child.run_id,
            profile=child.profile.name,
            title=child.title,
            outcome=outcome,
            usage=usage,
            duration_ms=duration_ms,
        )

        return ChildRunResult(content=output, metadata=metadata.model_dump(mode='json'))

    async def _run_to_finish(
        self, context: ToolExecutionContext[Deps], child: ChildRun[Deps], prompt: str
    ) -> tuple[ChildRunOutcome, str]:
        ended = await child.resolve_outcome(self._run_to_completion(context, child, prompt))
        if isinstance(ended, DeferredToolRequests):
            raise build_approval_required(ended, conversation_id=child.conversation_id, profile=child.profile.name)

        return ended

    async def _run_to_completion(
        self, context: ToolExecutionContext[Deps], child: ChildRun[Deps], prompt: str
    ) -> DeferredToolRequests | str:
        async with self._running, asyncio.timeout(child.profile.timeout_seconds):
            pending = await load_pending_requests(child.store, child.conversation_id)
            if pending is None:
                return await child.run_until_approval(prompt, None)
            if context.approved and not has_shown_calls(pending, context.approval_metadata):
                return pending

            resume = answer_requests(pending, approved=context.approved)
            return await child.run_until_approval(None if context.approved else prompt, resume)


async def _resolve_conversation_id(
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
