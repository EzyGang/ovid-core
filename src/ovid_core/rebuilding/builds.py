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
    a replaced build stays open until its runs and these children end.
    """

    configuration: Configuration
    agent: OvidAgent[Deps, Output]
    close: Callable[[], Awaitable[None]]
    child_profiles: tuple[ChildProfile[Deps], ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class RebuildRules[Configuration, Build: AgentBuild[Any, Any, Any]]:
    """`load` returns the present configuration, and `build` builds an agent for it.

    - `build` can run while an earlier build has active runs, so it must not change or take over what these runs use.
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
    """New work uses the newest build. A replaced build stays open until its runs and its background children end."""

    def __init__(self, first: Build, *, rules: RebuildRules[Configuration, Build]) -> None:
        self._current = _OpenBuild(first)
        self._rules = rules
        self._retired: list[_RetiredBuild[Build]] = []
        self._closed = False
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def use(self) -> AsyncGenerator[Build]:
        async with self._lock:
            await self._update(during_runs=True)
            current = self._current
            current.start_run()
        try:
            yield current.build
        finally:
            current.end_run()

    async def get_current(self) -> Build:
        """While the newest build has active runs, return it also after a change of the configuration."""
        async with self._lock:
            await self._update(during_runs=False)
            return self._current.build

    async def close(self) -> None:
        """Refuse new runs and wait for the active ones.

        The caller stops the background children first, so this method does not wait for them.
        """
        # A run inside an active run needs the lock to get its error, so the wait for the runs does not hold it.
        async with self._lock:
            if not self._closed:
                self._closed = True
                self._retire()
        retired = tuple(self._retired)
        if not retired:
            return

        for build in retired:
            await build.idle.wait()
            build.children.cancel()
        timeout = self._rules.close_timeout_seconds
        _, pending = await asyncio.wait([build.closing for build in retired], timeout=timeout)
        for closing in pending:
            closing.cancel()
        if pending:
            logger.warning(f'{len(pending)} agent builds did not close within {timeout} s')

    async def _update(self, *, during_runs: bool) -> None:
        if self._closed:
            raise RuntimeError('the rebuilding agent is closed')
        configuration = await self._rules.load()
        await self._stop_children(configuration)
        if self._rules.is_same(configuration, self._current.build.configuration):
            return
        if not during_runs and not self._current.idle.is_set():
            return

        replacement = await build_current(configuration, rules=self._rules)
        self._retire()
        self._current = _OpenBuild(replacement)
        # A run can start a child during the build, and the configuration can change during the build.
        await self._stop_children(replacement.configuration)

    async def _stop_children(self, configuration: Configuration) -> None:
        background = self._rules.background
        if background is None:
            return
        for build in (self._current.build, *[retired.build for retired in self._retired]):
            if self._rules.is_same(configuration, build.configuration):
                continue
            reason = self._rules.get_stop_reason(build.configuration, configuration)
            if reason is not None:
                await background.cancel_for_profiles(build.child_profiles, reason=reason)

    def _retire(self) -> None:
        retired = _RetiredBuild(self._current, self._wait_for_children)
        self._retired.append(retired)
        retired.closing.add_done_callback(lambda _: self._retired.remove(retired))

    async def _wait_for_children(self, build: Build) -> None:
        background = self._rules.background
        if background is None:
            return
        # A run can start a child after the change that replaced its build.
        await self._stop_children(self._current.build.configuration)
        await background.wait_for_profiles(build.child_profiles)


class _OpenBuild[Build: AgentBuild[Any, Any, Any]]:
    def __init__(self, build: Build) -> None:
        self.build = build
        self.idle = asyncio.Event()
        self.idle.set()
        self._active = 0

    def start_run(self) -> None:
        self._active += 1
        self.idle.clear()

    def end_run(self) -> None:
        self._active -= 1
        if self._active == 0:
            self.idle.set()


class _RetiredBuild[Build: AgentBuild[Any, Any, Any]]:
    """It closes when its runs and its background children end, or when the wait for the children is cancelled."""

    def __init__(self, current: _OpenBuild[Build], wait_for_children: Callable[[Build], Awaitable[None]]) -> None:
        self.build = current.build
        self.idle = current.idle
        self.children = asyncio.create_task(self._wait(wait_for_children))
        self.closing = asyncio.create_task(self._close())

    async def _wait(self, wait_for_children: Callable[[Build], Awaitable[None]]) -> None:
        await self.idle.wait()
        await wait_for_children(self.build)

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
