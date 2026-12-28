import asyncio

import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core.authentication import (
    AuthenticationInteraction,
    AuthenticationService,
    CompletedAuthenticationInteraction,
    FailedAuthenticationInteraction,
    ProgressAuthenticationInteraction,
    ProviderDefinition,
    ProviderRegistry,
    SignInSessions,
    StoredAPIKeyBinding,
)
from ovid_core.errors import AuthenticationError
from tests.authentication.test_authentication import MemoryStore, build_provider_loader, build_provider_option


FAILED = FailedAuthenticationInteraction(reason='provider_error')


class FakeSession:
    """A sign-in session that ends with `result` at its first poll."""

    def __init__(self, result: AuthenticationInteraction = CompletedAuthenticationInteraction()) -> None:
        self.result = result
        self.cancelled = False
        self.can_start, self.can_poll = asyncio.Event(), asyncio.Event()
        self.can_poll.set()

    async def start(self) -> AuthenticationInteraction:
        await self.can_start.wait()
        return ProgressAuthenticationInteraction(stage='starting')

    async def poll(self) -> AuthenticationInteraction | None:
        await self.can_poll.wait()
        return self.result

    async def submit(self, value: SecretStr) -> AuthenticationInteraction:
        return self.result

    async def cancel(self) -> None:
        self.cancelled = True


class FakeFlow:
    id: str = 'browser'
    label: str = 'Browser'

    def __init__(self, *sessions: FakeSession) -> None:
        self._sessions = iter(sessions)

    async def create_session(self) -> FakeSession:
        return next(self._sessions)


def build_service(*sessions: FakeSession) -> AuthenticationService:
    for session in sessions:
        session.can_start.set()
    definition = ProviderDefinition(
        id='oauth',
        label='OAuth',
        flows=(FakeFlow(*sessions),),
        credentials=StoredAPIKeyBinding(MemoryStore[SecretStr]()),
        load_models=build_provider_loader(build_provider_option('oauth')),
    )
    return AuthenticationService(ProviderRegistry((definition,)))


async def get_state(service: AuthenticationService) -> str:
    return (await service.get_status()).providers[0].state


async def test_two_starts_at_the_same_time_leave_one_session_for_the_owner() -> None:
    sessions, first, second = SignInSessions(), FakeSession(), FakeSession()
    starts = [asyncio.create_task(sessions.start('p', session)) for session in (first, second)]
    await asyncio.sleep(0)
    first.can_start.set()
    second.can_start.set()

    [replaced, active] = await asyncio.gather(*starts)

    assert (first.cancelled, second.cancelled, sessions.states) == (True, False, {'p': 'pending'})
    with pytest.raises(AuthenticationError, match='not active'):
        await sessions.poll(replaced.session_id)
    assert (await sessions.poll(active.session_id)).interaction == CompletedAuthenticationInteraction()
    assert sessions.states == {}


async def test_a_sign_out_during_a_start_ends_the_session_and_does_not_wait_for_another_owner() -> None:
    sessions, starting, other = SignInSessions(), FakeSession(), FakeSession()
    start = asyncio.create_task(sessions.start('p', starting))
    await asyncio.sleep(0)
    sign_out = asyncio.create_task(sessions.cancel_owner('p'))
    other.can_start.set()

    kept = await sessions.start('q', other)
    starting.can_start.set()
    started = await start
    await sign_out

    assert (starting.cancelled, other.cancelled, sessions.states) == (True, False, {'q': 'pending'})
    with pytest.raises(AuthenticationError, match='not active'):
        await sessions.poll(started.session_id)
    assert await sessions.cancel(kept.session_id) == 'q'
    assert other.cancelled


async def test_two_polls_at_the_same_time_both_get_the_end_of_the_session() -> None:
    session = FakeSession()
    session.can_poll.clear()
    service = build_service(session)
    started = await service.start('oauth', 'browser')
    polls = [asyncio.create_task(service.poll(started.session_id)) for _ in range(2)]
    await asyncio.sleep(0)
    session.can_poll.set()

    assert [(await poll).interaction for poll in polls] == [CompletedAuthenticationInteraction()] * 2
    assert await get_state(service) == 'disconnected'


async def test_a_new_start_replaces_the_session_and_a_failure_shows_in_the_status() -> None:
    service = build_service(FakeSession(), FakeSession(), FakeSession(FAILED))
    first = await service.start('oauth', 'browser')
    second = await service.start('oauth', 'browser')

    with pytest.raises(AuthenticationError, match='not active'):
        await service.cancel(first.session_id)
    assert not (await service.cancel(second.session_id)).configured
    with pytest.raises(AuthenticationError, match='not active'):
        await service.submit(second.session_id, SecretStr('secret'))

    third = await service.start('oauth', 'browser')
    assert (await service.poll(third.session_id)).interaction == FAILED
    assert await get_state(service) == 'failed'


async def test_late_failure_of_a_replaced_session_keeps_the_new_session_pending() -> None:
    replaced = FakeSession(FAILED)
    replaced.can_poll.clear()
    service = build_service(replaced, FakeSession())
    first = await service.start('oauth', 'browser')
    poll = asyncio.create_task(service.poll(first.session_id))
    await asyncio.sleep(0)

    await service.start('oauth', 'browser')
    replaced.can_poll.set()
    await poll

    assert await get_state(service) == 'pending'


async def test_failed_start_releases_the_session_and_leaves_the_provider_disconnected(mocker: MockerFixture) -> None:
    session = FakeSession()
    mocker.patch.object(session, 'start', side_effect=AuthenticationError('callback port is in use'))
    service = build_service(session)

    with pytest.raises(AuthenticationError, match='callback port is in use'):
        await service.start('oauth', 'browser')

    assert session.cancelled
    assert await get_state(service) == 'disconnected'


async def test_authentication_service_rejects_unknown_provider_and_flow() -> None:
    service = build_service()

    with pytest.raises(AuthenticationError, match='not available'):
        await service.start('missing', 'browser')
    with pytest.raises(AuthenticationError, match='not available'):
        await service.start('oauth', 'missing')
    with pytest.raises(AuthenticationError, match='not available'):
        await service.disconnect('missing')
