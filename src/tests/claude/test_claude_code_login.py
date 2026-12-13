import asyncio
from urllib.parse import parse_qs, urlsplit

import pytest

from ovid_core.claude import ClaudeAuth, MemoryClaudeTokenStore
from ovid_core.errors import ClaudeAuthError, ClaudeLoginRejectedError
from tests.support.claude_oauth import TOKEN_URL, FakeClaudeServer, build_claude_config


def _get_state(url: str) -> str:
    return parse_qs(urlsplit(url).query)['state'][0]


@pytest.mark.parametrize(
    'pasted',
    [
        'code-1#{state}',
        'https://platform.claude.com/oauth/code/callback?code=code-1&state={state}',
        'code=code-1&state={state}',
        '  code-1  ',
    ],
)
async def test_code_login_accepts_every_pasted_form(pasted: str) -> None:
    server = FakeClaudeServer()
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_code_login()
        state = _get_state(login.authorization_url)
        waiting = asyncio.create_task(login.wait())
        await login.submit(pasted.format(state=state))
        await waiting

    assert parse_qs(urlsplit(login.authorization_url).query)['redirect_uri'] == [
        'https://platform.claude.com/oauth/code/callback'
    ]
    body = server.get_bodies(TOKEN_URL)[0]
    assert (body['code'], body['state']) == ('code-1', state)
    assert body['redirect_uri'] == 'https://platform.claude.com/oauth/code/callback'
    assert await store.load() is not None


@pytest.mark.parametrize('pasted', ['code-1#other-state', 'https://platform.claude.com/x?code=code-1&state=other'])
async def test_code_login_with_a_different_state_is_rejected(pasted: str) -> None:
    server = FakeClaudeServer()
    store = MemoryClaudeTokenStore()
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        login = await auth.start_code_login()
        waiting = asyncio.create_task(login.wait())
        await login.submit(pasted)
        with pytest.raises(ClaudeLoginRejectedError):
            await waiting
        with pytest.raises(ClaudeAuthError, match='not pending'):
            await login.submit('code-2')

    assert server.requests == []
    assert await store.load() is None


@pytest.mark.parametrize('pasted', ['', '  ', '#state', 'https://platform.claude.com/x?state=s'])
async def test_code_login_requires_a_code(pasted: str) -> None:
    async with ClaudeAuth.create_ephemeral(config=build_claude_config()) as auth:
        login = await auth.start_code_login()
        with pytest.raises(ClaudeAuthError, match='needs an authorization code'):
            await login.submit(pasted)
        await login.cancel()


async def test_code_login_times_out() -> None:
    async with ClaudeAuth.create_ephemeral(config=build_claude_config(login_timeout_seconds=0.01)) as auth:
        login = await auth.start_code_login()
        with pytest.raises(ClaudeAuthError, match='Claude code login timed out'):
            await login.wait()
