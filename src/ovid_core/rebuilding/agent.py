from collections.abc import AsyncGenerator, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from ovid_core.agent_runtime import PendingContent
from ovid_core.agents import AgentRuntime, AgentStream, OvidAgent
from ovid_core.compaction.models import CompactionResult
from ovid_core.messages import AgentMessage, AppEntryPart, UserContent
from ovid_core.persistence import RunJournal
from ovid_core.rebuilding.builds import AgentBuild, AgentBuilds, RebuildRules, build_current
from ovid_core.runtime import ConversationId, DeferredRunResult, RunId, RunResult
from ovid_core.tools import DeferredToolResume, InterruptedRunResume
from ovid_core.usage import UsageTracker


@dataclass(frozen=True, slots=True)
class RebuildingAgent[Configuration, Deps, Output, Build: AgentBuild[Any, Any, Any]]:
    """`agent` uses the newest build for each run. It stays the same object, so a server can register it once."""

    agent: OvidAgent[Deps, Output]
    _builds: AgentBuilds[Configuration, Build]

    async def close(self) -> None:
        """Wait for the active runs and close all builds. Stop the background children first."""
        await self._builds.close()

    async def get_current_build(self) -> Build:
        """Return the build of the active run, or the build for the present configuration when no run is active."""
        return await self._builds.get_current()


class _RebuildingRuntime[Deps, Output](AgentRuntime[Deps, Output]):
    def __init__(self, builds: AgentBuilds[Any, Any]) -> None:
        self._builds = builds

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
    ) -> RunResult[Output] | DeferredRunResult:
        async with self._builds.use() as build:
            return await build.agent.run(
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
    ) -> AbstractAsyncContextManager[AgentStream[Output]]:
        return self._stream(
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
        journal: RunJournal | None,
        entries: tuple[AppEntryPart, ...],
        pending: PendingContent | None,
    ) -> AsyncGenerator[AgentStream[Output]]:
        async with (
            self._builds.use() as build,
            build.agent.stream(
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
            ) as stream,
        ):
            yield stream

    async def compact(self, messages: tuple[AgentMessage, ...], *, instructions: str | None) -> CompactionResult:
        async with self._builds.use() as build:
            return await build.agent.compact(messages, instructions=instructions)


async def create_rebuilding_agent[Configuration, Build: AgentBuild[Any, Any, Any]](
    rules: RebuildRules[Configuration, Build],
) -> RebuildingAgent[Configuration, Any, Any, Build]:
    """Build the agent for the present configuration. Each later run first loads the configuration again."""
    first = await build_current(await rules.load(), rules=rules)
    builds = AgentBuilds(first, rules=rules)
    agent = OvidAgent[Any, Any](
        runtime=_RebuildingRuntime(builds), diagnostics=first.agent.diagnostics, redactor=first.agent.redactor
    )

    return RebuildingAgent(agent=agent, _builds=builds)
