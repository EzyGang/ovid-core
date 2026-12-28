import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from operator import eq
from typing import Any

from ovid_core.agents import OvidAgent
from ovid_core.child_runs.background import BackgroundChildRuns
from ovid_core.child_runs.models import ChildProfile
from ovid_core.errors import AgentRebuildError


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AgentBuild[Configuration, Deps, Output]:
    """One build of an agent. Add your own fields in a subclass.

    `close` releases what the build opened. Give `child_profiles` when the agent starts background children, because
    a replaced build stays open until these children end.
    """

    configuration: Configuration
    agent: OvidAgent[Deps, Output]
    close: Callable[[], Awaitable[None]]
    child_profiles: tuple[ChildProfile[Deps], ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class RebuildRules[Configuration, Build: AgentBuild[Any, Any, Any]]:
    """`load` returns the present configuration, and `build` builds an agent for it.

    - `is_same` compares two configurations. The default is `==`.
    - `get_stop_reason` returns why the background children of the first configuration must stop under the second one,
      or `None`. By default, they continue.
    - `create_change_error` creates the error for a configuration that changed during each of three builds.
    """

    load: Callable[[], Awaitable[Configuration]]
    build: Callable[[Configuration], Awaitable[Build]]
    is_same: Callable[[Configuration, Configuration], bool] = eq
    background: BackgroundChildRuns | None = None
    get_stop_reason: Callable[[Configuration, Configuration], str | None] = lambda _old, _new: None
    create_change_error: Callable[[], Exception] = AgentRebuildError
    close_timeout_seconds: float = 10


class AgentBuilds[Configuration, Build: AgentBuild[Any, Any, Any]]:
    """New work uses the newest build. A replaced build stays open until its background children end."""

    def __init__(self, first: Build, *, rules: RebuildRules[Configuration, Build]) -> None:
        self._current = first
        self._rules = rules
        self._retired: list[_RetiredBuild[Build]] = []
        self._closed = False
        self._lock = asyncio.Lock()
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @asynccontextmanager
    async def use(self) -> AsyncGenerator[Build]:
        async with self._lock:
            await self._update(wait_for_runs=True)
            build = self._current
            self._active += 1
            self._idle.clear()
        try:
            yield build
        finally:
            self._active -= 1
            if self._active == 0:
                self._idle.set()

    async def get_current(self) -> Build:
        """During a run, return the build of that run, also after a change of the configuration."""
        async with self._lock:
            await self._update(wait_for_runs=False)
            return self._current

    async def close(self) -> None:
        """The caller stops the background children first, so this method does not wait for them."""
        async with self._lock:
            if self._closed:
                return

            self._closed = True
            await self._idle.wait()
            self._retire(self._current)
            for retired in self._retired:
                retired.children.cancel()
            timeout = self._rules.close_timeout_seconds
            _, pending = await asyncio.wait([retired.closing for retired in self._retired], timeout=timeout)
            for closing in pending:
                closing.cancel()
            if pending:
                logger.warning(f'{len(pending)} agent builds did not close within {timeout} s')

    async def _update(self, *, wait_for_runs: bool) -> None:
        if self._closed:
            raise RuntimeError('the rebuilding agent is closed')
        configuration = await self._rules.load()
        if self._rules.is_same(configuration, self._current.configuration):
            return

        await self._stop_children(configuration)
        if self._active and not wait_for_runs:
            return
        # A new build can take over services that the runs share, so it waits for the runs.
        await self._idle.wait()
        replacement = await build_current(configuration, rules=self._rules)
        self._retire(self._current)
        self._current = replacement
        # A run can start a child during the wait, and the configuration can change during the build.
        await self._stop_children(replacement.configuration)

    async def _stop_children(self, configuration: Configuration) -> None:
        background = self._rules.background
        if background is None:
            return
        for build in (self._current, *[retired.build for retired in self._retired]):
            reason = self._rules.get_stop_reason(build.configuration, configuration)
            if reason is not None:
                await background.cancel_for_profiles(build.child_profiles, reason=reason)

    def _retire(self, build: Build) -> None:
        retired = _RetiredBuild(build, self._rules.background)
        self._retired.append(retired)
        retired.closing.add_done_callback(lambda _: self._retired.remove(retired))


class _RetiredBuild[Build: AgentBuild[Any, Any, Any]]:
    """It closes when its background children end, or when the wait for these children is cancelled."""

    def __init__(self, build: Build, background: BackgroundChildRuns | None) -> None:
        self.build = build
        self.children = asyncio.create_task(
            asyncio.sleep(0) if background is None else background.wait_for_profiles(build.child_profiles)
        )
        self.closing = asyncio.create_task(self._close())

    async def _close(self) -> None:
        await asyncio.wait((self.children,))
        try:
            await self.build.close()
        except Exception:
            logger.exception('An agent build did not close')


async def build_current[Configuration, Build: AgentBuild[Any, Any, Any]](
    configuration: Configuration, *, rules: RebuildRules[Configuration, Build]
) -> Build:
    """The configuration can change during a build, and the build itself can refresh a login that expires soon."""
    for _ in range(3):
        build = await rules.build(configuration)
        try:
            configuration = await rules.load()
        except BaseException:
            await build.close()
            raise
        if rules.is_same(configuration, build.configuration):
            return build
        await build.close()

    raise rules.create_change_error()
