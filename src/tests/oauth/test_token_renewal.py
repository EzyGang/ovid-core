import asyncio
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from traceback import format_exception

import httpx2
import pytest
from pytest_mock import MockerFixture

from ovid_core.claude import (
    ClaudeAuth,
    ClaudeTokens,
    ClaudeTokenSnapshot,
    ClaudeTokenStore,
    KeyringClaudeTokenStore,
    MemoryClaudeTokenStore,
)
from ovid_core.errors import ClaudeAuthError, ErrorCode
from tests.support.claude_oauth import build_claude_config, build_token_payload
from tests.support.helpers import make_claude_tokens, parse_json_body


@dataclass
class SingleUseProvider:
    """A provider that accepts each refresh token once, and holds the accepted answer until `release`."""

    accepted: asyncio.Event = field(default_factory=asyncio.Event)
    refused: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)
    used: set[str] = field(default_factory=set)

    async def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        token = str(parse_json_body(request)['refresh_token'])
        if token in self.used:
            self.refused.set()
            return httpx2.Response(400, json={'error': 'invalid_grant'})
        self.used.add(token)
        self.accepted.set()
        await self.release.wait()
        return httpx2.Response(200, json=build_token_payload(suffix='renewed'))


class PlainTokenStore:
    """A store with only the methods of `TokenStore`, as an application wrote it before."""

    def __init__(self) -> None:
        self._memory = MemoryClaudeTokenStore()

    async def load(self) -> ClaudeTokens | None:
        return await self._memory.load()

    async def save(self, tokens: ClaudeTokens) -> None:
        await self._memory.save(tokens)

    async def delete(self) -> None:
        raise AssertionError('A delete without a revision can remove a newer login')

    async def load_snapshot(self) -> ClaudeTokenSnapshot:
        return await self._memory.load_snapshot()

    async def compare_and_swap(self, expected_revision: int, tokens: ClaudeTokens) -> bool:
        return await self._memory.compare_and_swap(expected_revision, tokens)


@asynccontextmanager
async def _open_auth(provider: SingleUseProvider, store: ClaudeTokenStore) -> AsyncGenerator[ClaudeAuth]:
    transport = httpx2.MockTransport(provider.handle_request)
    async with (
        httpx2.AsyncClient(transport=transport, timeout=None) as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        yield auth


def _share_memory() -> Callable[[], ClaudeTokenStore]:
    store = MemoryClaudeTokenStore()
    return lambda: store


@pytest.mark.usefixtures('keyring_values')
@pytest.mark.parametrize('open_store', [_share_memory(), KeyringClaudeTokenStore], ids=['memory', 'keyring'])
async def test_two_processes_that_renew_one_login_both_get_the_new_token(
    open_store: Callable[[], ClaudeTokenStore],
) -> None:
    provider = SingleUseProvider()
    await open_store().save(make_claude_tokens(expired=True))
    async with _open_auth(provider, open_store()) as winner, _open_auth(provider, open_store()) as loser:
        winning = asyncio.create_task(winner._request_tokens())
        await provider.accepted.wait()
        losing = asyncio.create_task(loser._request_tokens())
        await provider.refused.wait()
        await asyncio.sleep(0.05)
        provider.release.set()

        renewed = await winning
        assert await losing == renewed

    assert renewed.refresh_token.get_secret_value() == 'sk-ant-ort01-renewed'
    assert await open_store().load() == renewed


async def test_a_save_just_before_the_delete_keeps_the_newer_login(mocker: MockerFixture) -> None:
    mocker.patch('ovid_core.oauth.refresh._OTHER_SAVE_SECONDS', 0)
    store, newer = MemoryClaudeTokenStore(), make_claude_tokens(suffix='newer')
    compare_and_delete = store.compare_and_delete

    async def delete_late(revision: int) -> bool:
        await store.save(newer)
        return await compare_and_delete(revision)

    mocker.patch.object(store, 'compare_and_delete', side_effect=delete_late)
    await store.save(make_claude_tokens(expired=True))
    async with _open_auth(SingleUseProvider(used={'sk-ant-ort01-old'}), store) as auth:
        assert await auth._request_tokens() == newer

    assert await store.load() == newer


async def test_a_store_without_a_conditional_delete_keeps_the_ended_login_as_rejected(mocker: MockerFixture) -> None:
    mocker.patch('ovid_core.oauth.refresh._OTHER_SAVE_SECONDS', 0)
    store, ended = PlainTokenStore(), make_claude_tokens(expired=True)
    await store.save(ended)
    async with _open_auth(SingleUseProvider(used={'sk-ant-ort01-old'}), store) as auth:
        with pytest.raises(ClaudeAuthError, match='login ended'):
            await auth._request_tokens()
        assert await auth.is_login_rejected()

    assert await store.load() == ended


async def test_a_cancel_during_a_renewal_leaves_the_new_token_in_the_store() -> None:
    provider, store = SingleUseProvider(), MemoryClaudeTokenStore()
    await store.save(make_claude_tokens(expired=True))
    async with _open_auth(provider, store) as auth:
        request = asyncio.create_task(auth._request_tokens())
        await provider.accepted.wait()
        for _ in range(2):
            request.cancel()
            await asyncio.sleep(0)
        provider.release.set()
        with pytest.raises(asyncio.CancelledError):
            await request

        renewed = await auth._request_tokens()

    assert renewed.refresh_token.get_secret_value() == 'sk-ant-ort01-renewed'
    assert await store.load() == renewed


async def test_a_provider_that_does_not_answer_cannot_hold_a_cancel(mocker: MockerFixture) -> None:
    mocker.patch('ovid_core.oauth.refresh.REFRESH_TIMEOUT_SECONDS', 0.1)
    provider, store = SingleUseProvider(), MemoryClaudeTokenStore()
    original = make_claude_tokens().model_copy(update={'expires_at': time.time() - 1})
    await store.save(original)
    async with _open_auth(provider, store) as auth, asyncio.timeout(2):
        cancelled = asyncio.create_task(auth._request_tokens())
        await provider.accepted.wait()
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled

        provider.used.clear()
        with pytest.raises(ClaudeAuthError, match='refresh failed') as failure:
            await auth._request_tokens()

    assert failure.value.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert 'sk-ant' not in ''.join(format_exception(failure.value))
    assert await store.load() == original
