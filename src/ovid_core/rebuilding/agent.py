from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Unpack

from ovid_core.agent_runtime import RunOptions, StreamOptions
from ovid_core.agents import AgentRuntime, AgentStream, OvidAgent
from ovid_core.compaction.models import CompactionResult
from ovid_core.messages import AgentMessage, UserContent
from ovid_core.rebuilding.builds import AgentBuild, AgentBuilds, RebuildRules, build_current
from ovid_core.runtime import DeferredRunResult, RunResult


@dataclass(frozen=True, slots=True)
class RebuildingAgent[Configuration, Deps, Output, Build: AgentBuild[Any, Any, Any]]:
    """`agent` uses the newest build for each run. It stays the same object, so a server can register it once."""

    agent: OvidAgent[Deps, Output]
    _builds: AgentBuilds[Configuration, Build]

    async def close(self) -> None:
        """Refuse new runs, wait for the active runs and close all builds. Stop the background children first."""
        await self._builds.close()

    async def get_current_build(self) -> Build:
        """Return the newest build. Without an active run, it is the build of the present configuration."""
        return await self._builds.get_current()


class _RebuildingRuntime[Deps, Output](AgentRuntime[Deps, Output]):
    def __init__(self, builds: AgentBuilds[Any, Any]) -> None:
        self._builds = builds

    async def run(
        self, prompt: str | Sequence[UserContent] | None, **options: Unpack[RunOptions[Deps]]
    ) -> RunResult[Output] | DeferredRunResult:
        async with self._builds.use() as build:
            return await build.agent.run(prompt, **options)

    @asynccontextmanager
    async def stream(
        self, prompt: str | Sequence[UserContent] | None, **options: Unpack[StreamOptions[Deps]]
    ) -> AsyncGenerator[AgentStream[Output]]:
        async with self._builds.use() as build, build.agent.stream(prompt, **options) as stream:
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
