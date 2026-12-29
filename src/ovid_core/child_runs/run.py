from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from contextvars import ContextVar

from ovid_core.child_runs.approvals import answer_requests
from ovid_core.child_runs.messages import ChildInbox
from ovid_core.child_runs.models import (
    PREVIEW_CHARS,
    ChildProfile,
    ChildRunMetadata,
    ChildRunOutcome,
    ChildRunStarted,
    ChildRunStore,
)
from ovid_core.errors import ContextWindowError, OvidCoreError, UsageLimitError
from ovid_core.journal import RunEndOutcome
from ovid_core.runs import RunCoordinator
from ovid_core.runtime.events import (
    AgentEvent,
    MessagesEnqueuedEvent,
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
from ovid_core.tools.deferred import DeferredToolRequests, DeferredToolResume
from ovid_core.usage.tracking import UsageTracker


# The task tool of a child run sees the depth of that child, because the child runs in the task of the tool call.
child_depth: ContextVar[int] = ContextVar('child_depth', default=0)
# A background child runs in a task of the service, and it gets no tool of the child run capability.
in_background_child: ContextVar[bool] = ContextVar('in_background_child', default=False)

_FORWARDED = (ToolCallEvent, ToolResultEvent, ToolDeferredEvent, UsageUpdateEvent, ProviderRetryEvent)


class ChildRun[Deps]:
    def __init__(
        self,
        deps: Deps,
        profile: ChildProfile[Deps],
        *,
        title: str | None,
        store: ChildRunStore,
        conversation_id: ConversationId,
        tracker: UsageTracker,
        forward: Callable[[AgentEvent], Awaitable[None]],
        shutdown_grace_seconds: float,
        inbox: ChildInbox | None = None,
    ) -> None:
        self.deps = deps
        self.profile = profile
        self.title = title
        self.store = store
        self.conversation_id = conversation_id
        self.tracker = tracker
        self.forward = forward
        self.inbox = inbox
        # A child never resumes an interrupted run, so the coordinator never checks the restart limit.
        self.coordinator = RunCoordinator(store, shutdown_grace_seconds=shutdown_grace_seconds, resume_restart_limit=1)
        self.run_id = RunId.new()
        self.text: list[str] = []
        self.answered_calls: frozenset[str] = frozenset()
        self._starts_response = False

    def build_started(self, *, depth: int, prompt: str, background: bool = False) -> ChildRunStarted:
        return ChildRunStarted(
            child_conversation_id=self.conversation_id,
            child_run_id=self.run_id,
            profile=self.profile.name,
            title=self.title,
            depth=depth,
            prompt=prompt[:PREVIEW_CHARS],
            background=background,
        )

    def build_metadata(
        self, *, outcome: ChildRunOutcome, duration_ms: int, background: bool = False
    ) -> ChildRunMetadata:
        return ChildRunMetadata(
            child_conversation_id=self.conversation_id,
            child_run_id=self.run_id,
            profile=self.profile.name,
            title=self.title,
            outcome=outcome,
            usage=self.tracker.usage,
            duration_ms=duration_ms,
            background=background,
        )

    async def stream(self, prompt: str | None, resume: DeferredToolResume | None) -> DeferredToolRequests | str:
        self.answered_calls = frozenset() if resume is None else frozenset(resume.answers)
        async with self.coordinator.stream(
            self.profile.agent,
            prompt,
            resume=resume,
            deps=self.deps,
            conversation_id=self.conversation_id,
            run_id=self.run_id,
            usage_tracker=self.tracker,
            client_request_id=None,
            pending=None,
        ) as stream:
            with nullcontext() if self.inbox is None else self.inbox.attach(stream):
                async for event in stream:
                    await self._handle_event(event)
            result = stream.result

        return result.requests if isinstance(result, DeferredRunResult) else result.output

    async def _handle_event(self, event: AgentEvent) -> None:
        """The last text stays until the child writes new text, because a stopped child can end with tool calls only."""
        if isinstance(event, MessagesEnqueuedEvent) and self.inbox is not None:
            self.inbox.mark_read(event)
        if isinstance(event, ModelRequestStartedEvent | MessagesEnqueuedEvent):
            self._starts_response = True
        elif isinstance(event, TextDeltaEvent):
            if self._starts_response:
                self.text.clear()
                self._starts_response = False
            self.text.append(event.content)
        elif isinstance(event, _FORWARDED):
            await self.forward(event)

    async def run_until_approval(
        self, prompt: str | None, resume: DeferredToolResume | None
    ) -> DeferredToolRequests | str:
        ended = await self.stream(prompt, resume)
        while isinstance(ended, DeferredToolRequests) and all(call.kind != 'approval' for call in ended.calls):
            self.run_id = RunId.new()
            ended = await self.stream(None, answer_requests(ended, approved=False))

        return ended

    async def resolve_outcome(
        self, segment: Awaitable[DeferredToolRequests | str]
    ) -> tuple[RunEndOutcome, str] | DeferredToolRequests:
        try:
            ended = await segment
        except TimeoutError:
            return 'timeout', ''.join(self.text)
        except ContextWindowError as error:
            return 'context_overflow', str(error)
        except UsageLimitError as error:
            return 'usage_limit', '\n\n'.join(filter(None, (str(error), ''.join(self.text))))
        except Exception as error:
            cause = type(error).__name__
            if not isinstance(error, OvidCoreError):
                # The message of an unknown error can hold private text, so the report gets only its type.
                return 'failed', f'Agent run failed ({cause})'
            text = str(error) or cause
            return 'failed', f'{text} ({error.details["cause"]})' if 'cause' in error.details else text

        return ended if isinstance(ended, DeferredToolRequests) else ('completed', ended)
