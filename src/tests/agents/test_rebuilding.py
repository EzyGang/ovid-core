import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import replace

import pytest
from pydantic_ai.models.test import TestModel
from pytest_mock import MockerFixture

from ovid_core.agents import AgentDefinition
from ovid_core.child_runs import BackgroundChildRuns, ChildProfile
from ovid_core.errors import AgentRebuildError, CompactionUnavailableError, CredentialError
from ovid_core.rebuilding import AgentBuild, RebuildingAgent, RebuildRules, create_rebuilding_agent
from ovid_core.routing import ModelRef
from tests.support.agent_helpers import create_agent_factory


type Managed = RebuildingAgent[str, None, str, AgentBuild[str, None, str]]


class Builds:
    """`selected` is the present configuration, and each load first takes one of the `next_selections`."""

    def __init__(self, mocker: MockerFixture) -> None:
        self.selected = 'first'
        self.next_selections: list[str] = []
        self.error: Exception | None = None
        self.error_after_build: Exception | None = None
        self.built: list[str] = []
        self.closed: list[str] = []
        self.close: Callable[[str], Awaitable[None]] = mocker.AsyncMock()
        self.rules = RebuildRules(load=self.load, build=self.build)

    async def load(self) -> str:
        if self.error is not None:
            raise self.error
        if self.next_selections:
            self.selected = self.next_selections.pop(0)
        selected = self.selected
        await asyncio.sleep(0)
        return selected

    async def build(self, configuration: str) -> AgentBuild[str, None, str]:
        self.built.append(configuration)
        self.error = self.error_after_build
        factory = create_agent_factory({'primary': TestModel(custom_output_text=configuration)})
        agent = await factory.build(
            AgentDefinition(model=ModelRef(name='primary'), deps_type=type(None), output_type=str)
        )

        async def close() -> None:
            self.closed.append(configuration)
            await self.close(configuration)

        return AgentBuild(configuration=configuration, agent=agent, close=close)

    async def open_agent(self) -> Managed:
        return await create_rebuilding_agent(self.rules)


async def test_a_run_inside_an_active_run_uses_a_change_and_the_active_run_keeps_its_build(
    mocker: MockerFixture,
) -> None:
    builds = Builds(mocker)
    managed = await builds.open_agent()

    async with asyncio.timeout(5), managed.agent.stream('First turn.', deps=None) as stream:
        builds.selected = 'second'
        assert (await managed.get_current_build()).configuration == 'first'
        assert (await managed.agent.run('Nested turn.', deps=None)).output == 'second'
        assert (await managed.get_current_build()).configuration == 'second'
        async for _event in stream:
            pass
        assert stream.result.output == 'first'
        assert (builds.built, builds.closed) == (['first', 'second'], [])

    await asyncio.sleep(0.01)
    with pytest.raises(CompactionUnavailableError):
        await managed.agent.compact(())
    assert builds.closed == ['first']
    await managed.close()
    await managed.close()
    assert builds.closed == ['first', 'second']
    with pytest.raises(RuntimeError):
        await managed.agent.run('Closed.', deps=None)


async def test_a_close_waits_for_the_active_run_and_refuses_a_run_inside_it(mocker: MockerFixture) -> None:
    builds = Builds(mocker)
    managed = await builds.open_agent()

    async with asyncio.timeout(5), managed.agent.stream('First turn.', deps=None) as stream:
        closing = asyncio.create_task(managed.close())
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match='closed'):
            await managed.agent.run('Nested turn.', deps=None)
        async for _event in stream:
            pass
        assert builds.closed == []

    await closing
    assert builds.closed == ['first']


async def test_parallel_runs_after_a_change_share_one_new_build(mocker: MockerFixture) -> None:
    builds = Builds(mocker)
    managed = await builds.open_agent()

    builds.next_selections = ['first', 'second']
    results = await asyncio.gather(*(managed.agent.run('Turn.', deps=None) for _ in range(3)))

    assert sorted(result.output for result in results) == ['first', 'second', 'second']
    assert builds.built.count('second') == 1
    await managed.close()


async def test_the_comparison_of_the_application_ignores_a_change(mocker: MockerFixture) -> None:
    builds = Builds(mocker)
    builds.rules = replace(builds.rules, is_same=lambda left, right: left[0] == right[0])
    managed = await builds.open_agent()

    builds.selected = 'fast'
    assert (await managed.agent.run('Turn.', deps=None)).output == 'first'
    await managed.close()


@pytest.mark.parametrize(('stop_reason', 'stops'), (('Stricter.', 1), (None, 0)))
async def test_a_change_stops_the_background_children_during_a_run_only_for_a_reason(
    mocker: MockerFixture, stop_reason: str | None, stops: int
) -> None:
    builds = Builds(mocker)
    background = mocker.create_autospec(BackgroundChildRuns, instance=True)
    builds.rules = replace(builds.rules, background=background)
    if stop_reason is not None:
        builds.rules = replace(builds.rules, get_stop_reason=lambda _old, _new: stop_reason)
    managed = await builds.open_agent()

    async with managed.agent.stream('First turn.', deps=None) as stream:
        builds.selected = 'second'
        await managed.get_current_build()
        assert background.cancel_for_profiles.await_args_list == [mocker.call((), reason='Stricter.')] * stops
        async for _event in stream:
            pass

    await managed.close()


async def test_children_of_a_replaced_build_stop_also_when_its_run_starts_them_after_the_change(
    mocker: MockerFixture,
) -> None:
    builds = Builds(mocker)
    background = mocker.create_autospec(BackgroundChildRuns, instance=True)
    builds.rules = replace(builds.rules, background=background, get_stop_reason=lambda old, new: f'{old} to {new}')
    managed = await builds.open_agent()

    async with asyncio.timeout(5), managed.agent.stream('First turn.', deps=None) as stream:
        builds.selected = 'second'
        await managed.agent.run('Nested turn.', deps=None)
        background.cancel_for_profiles.reset_mock()
        async for _event in stream:
            pass
        background.wait_for_profiles.assert_not_called()
    await asyncio.sleep(0.01)

    background.cancel_for_profiles.assert_awaited_once_with((), reason='first to second')
    background.wait_for_profiles.assert_awaited_once_with(())
    assert builds.closed == ['first']
    await managed.close()


async def test_a_replaced_build_closes_when_its_background_children_end(mocker: MockerFixture) -> None:
    builds, ended = Builds(mocker), asyncio.Event()
    background = mocker.create_autospec(BackgroundChildRuns, instance=True)

    async def wait_for_children(_profiles: tuple[ChildProfile[None], ...]) -> None:
        await ended.wait()

    background.wait_for_profiles.side_effect = wait_for_children
    builds.rules = replace(builds.rules, background=background)
    managed = await builds.open_agent()

    builds.selected = 'second'
    await managed.get_current_build()
    await asyncio.sleep(0)
    assert builds.closed == []
    ended.set()
    for _ in range(3):
        await asyncio.sleep(0)

    assert builds.closed == ['first']
    await managed.close()


async def test_a_build_that_does_not_close_stops_neither_the_next_build_nor_the_shutdown(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    builds = Builds(mocker)

    async def close(configuration: str) -> None:
        if configuration == 'first':
            raise RuntimeError('release failed')
        await asyncio.Event().wait()

    builds.close = close
    builds.rules = replace(builds.rules, close_timeout_seconds=0.01)
    managed = await builds.open_agent()

    builds.selected = 'second'
    assert (await managed.agent.run('Next turn.', deps=None)).output == 'second'
    await managed.close()

    assert builds.closed == ['first', 'second']
    assert [record.getMessage() for record in caplog.records if record.name == 'ovid_core.rebuilding.builds'] == [
        'An agent build did not close',
        '1 agent builds did not close within 0.01 s',
    ]


async def test_a_failed_change_never_falls_back_to_the_previous_agent(mocker: MockerFixture) -> None:
    builds = Builds(mocker)
    managed = await builds.open_agent()
    builds.error = CredentialError('Unavailable')

    with pytest.raises(CredentialError):
        await managed.agent.run('No old credentials.', deps=None)
    with pytest.raises(CredentialError):
        async with managed.agent.stream('No old credentials.', deps=None):
            pytest.fail('Unavailable credentials must block streaming')
    await managed.close()


async def test_a_failed_load_after_a_build_closes_that_build_and_a_later_load_works(mocker: MockerFixture) -> None:
    builds = Builds(mocker)
    managed = await builds.open_agent()

    builds.selected = 'second'
    builds.error_after_build = CredentialError('Unavailable')
    with pytest.raises(CredentialError):
        await managed.agent.run('Next turn.', deps=None)
    assert builds.closed == ['second']
    builds.error = builds.error_after_build = None

    assert (await managed.agent.run('Next turn.', deps=None)).output == 'second'
    await managed.close()


async def test_a_configuration_that_changes_during_each_build_raises_after_three_builds(mocker: MockerFixture) -> None:
    builds = Builds(mocker)
    builds.next_selections = ['1', '2', '3', '4']

    with pytest.raises(AgentRebuildError, match='changed during each build'):
        await builds.open_agent()

    assert builds.built == builds.closed == ['1', '2', '3']
