from abc import abstractmethod
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Protocol

from ovid_core.agent_build import AgentConstructionDiagnostics
from ovid_core.agent_definition import AgentDefinition, AgentModelSelector
from ovid_core.compaction.models import CompactionResult
from ovid_core.errors import ModelResolutionError
from ovid_core.messages.content import UserContent
from ovid_core.messages.models import AgentMessage, AppEntryPart
from ovid_core.persistence import RunJournal
from ovid_core.redaction import SecretRedactor
from ovid_core.routing.models import ResolvedModel
from ovid_core.runtime.events import AgentEvent
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult
from ovid_core.tools.deferred import DeferredToolResume, InterruptedRunResume
from ovid_core.usage.tracking import UsageTracker


@dataclass(slots=True)
class PendingContent:
    """User content for the first model request of a run, before the prompt.

    The runtime sets `sent` when that request is journaled and sent, so the caller can then forget the content.
    """

    items: tuple[str | tuple[UserContent, ...], ...]
    sent: bool = False


class AgentStream[Output](AsyncIterator[AgentEvent], Protocol):
    @property
    @abstractmethod
    def result(self) -> RunResult[Output] | DeferredRunResult: ...

    @abstractmethod
    def get_partial(self) -> PartialRunResult | None: ...

    @abstractmethod
    def steer(self, content: str | Sequence[UserContent]) -> str:
        """Send content to the next model request of this run, and return its `enqueue_id`.

        Raise `RunNotActiveError` when the run has ended.
        """

    @abstractmethod
    def follow_up(self, content: str | Sequence[UserContent]) -> str:
        """Send content when the model would end this run, and return its `enqueue_id`.

        Raise `RunNotActiveError` when the run has ended.
        """


class AgentRuntime[Deps, Output](Protocol):
    @abstractmethod
    async def run(
        self,
        prompt: str | Sequence[UserContent] | None,
        *,
        resume: DeferredToolResume | InterruptedRunResume | None,
        deps: Deps,
        messages: tuple[AgentMessage, ...],
        run_id: RunId | None,
        conversation_id: ConversationId | None,
        usage_tracker: UsageTracker | None,
        entries: tuple[AppEntryPart, ...],
    ) -> RunResult[Output] | DeferredRunResult: ...

    @abstractmethod
    def stream(
        self,
        prompt: str | Sequence[UserContent] | None,
        *,
        resume: DeferredToolResume | InterruptedRunResume | None,
        deps: Deps,
        messages: tuple[AgentMessage, ...],
        run_id: RunId | None,
        conversation_id: ConversationId | None,
        usage_tracker: UsageTracker | None,
        journal: RunJournal | None,
        entries: tuple[AppEntryPart, ...],
        pending: PendingContent | None,
    ) -> AbstractAsyncContextManager[AgentStream[Output]]: ...

    @abstractmethod
    async def compact(self, messages: tuple[AgentMessage, ...], *, instructions: str | None) -> CompactionResult: ...


class AgentCompiler(Protocol):
    @abstractmethod
    def compile[Deps, Output](
        self,
        definition: AgentDefinition[Deps, Output],
        resolved: ResolvedModel,
    ) -> AgentRuntime[Deps, Output]: ...


class OvidAgent[Deps, Output]:
    def __init__(
        self,
        *,
        runtime: AgentRuntime[Deps, Output],
        diagnostics: AgentConstructionDiagnostics,
        runtime_resolver: Callable[[AgentModelSelector], Awaitable[AgentRuntime[Deps, Output]]] | None = None,
        redactor: SecretRedactor | None = None,
        deps_type: type[Deps] | None = None,
    ) -> None:
        self._runtime = runtime
        self._runtime_resolver = runtime_resolver
        self.diagnostics = diagnostics
        self.redactor = redactor or SecretRedactor()
        self.deps_type = deps_type

    async def run(
        self,
        prompt: str | Sequence[UserContent] | None = None,
        *,
        resume: DeferredToolResume | InterruptedRunResume | None = None,
        deps: Deps,
        messages: tuple[AgentMessage, ...] = (),
        run_id: RunId | None = None,
        conversation_id: ConversationId | None = None,
        usage_tracker: UsageTracker | None = None,
        model: AgentModelSelector | None = None,
        entries: tuple[AppEntryPart, ...] = (),
    ) -> RunResult[Output] | DeferredRunResult:
        runtime = await self._resolve_runtime(model)

        return await runtime.run(
            prompt,
            resume=resume,
            deps=deps,
            messages=messages,
            run_id=run_id,
            conversation_id=conversation_id,
            usage_tracker=usage_tracker,
            entries=entries,
        )

    def stream(
        self,
        prompt: str | Sequence[UserContent] | None = None,
        *,
        resume: DeferredToolResume | InterruptedRunResume | None = None,
        deps: Deps,
        messages: tuple[AgentMessage, ...] = (),
        run_id: RunId | None = None,
        conversation_id: ConversationId | None = None,
        usage_tracker: UsageTracker | None = None,
        model: AgentModelSelector | None = None,
        journal: RunJournal | None = None,
        entries: tuple[AppEntryPart, ...] = (),
        pending: PendingContent | None = None,
    ) -> AbstractAsyncContextManager[AgentStream[Output]]:
        return self._stream(
            prompt,
            resume=resume,
            deps=deps,
            messages=messages,
            run_id=run_id,
            conversation_id=conversation_id,
            usage_tracker=usage_tracker,
            model=model,
            journal=journal,
            entries=entries,
            pending=pending,
        )

    @asynccontextmanager
    async def _stream(
        self,
        prompt: str | Sequence[UserContent] | None,
        *,
        resume: DeferredToolResume | InterruptedRunResume | None,
        deps: Deps,
        messages: tuple[AgentMessage, ...],
        run_id: RunId | None,
        conversation_id: ConversationId | None,
        usage_tracker: UsageTracker | None,
        model: AgentModelSelector | None,
        journal: RunJournal | None,
        entries: tuple[AppEntryPart, ...],
        pending: PendingContent | None,
    ) -> AsyncGenerator[AgentStream[Output]]:
        runtime = await self._resolve_runtime(model)

        async with runtime.stream(
            prompt,
            resume=resume,
            deps=deps,
            messages=messages,
            run_id=run_id,
            conversation_id=conversation_id,
            usage_tracker=usage_tracker,
            journal=journal,
            entries=entries,
            pending=pending,
        ) as stream:
            yield stream

    async def compact(self, messages: tuple[AgentMessage, ...], *, instructions: str | None = None) -> CompactionResult:
        """Compact `messages` outside a run with the compaction capability of this agent.

        Raise `CompactionUnavailableError` when the agent has no compaction capability.
        """
        return await self._runtime.compact(messages, instructions=instructions)

    async def _resolve_runtime(self, model: AgentModelSelector | None) -> AgentRuntime[Deps, Output]:
        if model is None:
            return self._runtime
        if self._runtime_resolver is None:
            raise ModelResolutionError('this agent does not support model overrides')

        return await self._runtime_resolver(model)

    def _get_runtime_for_adapter(self) -> AgentRuntime[Deps, Output]:
        return self._runtime
