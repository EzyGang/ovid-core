from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import cast
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx2
import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core.authentication import (
    BrowserAuthorizationAuthenticationInteraction,
    ClaudeCredentialBinding,
    CompletedAuthenticationInteraction,
    ConfirmationRequestedAuthenticationInteraction,
    FailedAuthenticationInteraction,
    create_claude_browser_authentication_flow,
    create_claude_code_authentication_flow,
)
from ovid_core.claude import CLAUDE_LOGIN_WARNING, ClaudeAuth, MemoryClaudeTokenStore
from ovid_core.errors import AuthenticationError, ClaudeAuthError
from tests.support.claude_oauth import FakeClaudeServer, build_claude_config


@asynccontextmanager
async def open_claude_auth(server: FakeClaudeServer, store: MemoryClaudeTokenStore) -> AsyncGenerator[ClaudeAuth]:
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        yield auth


def test_warning_names_the_claude_code_identity_and_the_risks() -> None:
    assert 'as Claude Code' in CLAUDE_LOGIN_WARNING
    assert "Anthropic's terms of use" in CLAUDE_LOGIN_WARNING
    assert 'act against your account' in CLAUDE_LOGIN_WARNING


async def test_browser_flow_shows_the_warning_then_accepts_a_pasted_redirect_url() -> None:
    store = MemoryClaudeTokenStore()
    async with open_claude_auth(FakeClaudeServer(), store) as auth, httpx2.AsyncClient(trust_env=False) as callbacks:
        flow = create_claude_browser_authentication_flow(auth=auth, http_client=callbacks)
        session = await flow.create_session()
        warning = await session.start()
        with pytest.raises(AuthenticationError, match='already started'):
            await session.start()
        with pytest.raises(AuthenticationError, match='Submit accept'):
            await session.submit(SecretStr('yes'))
        interaction = await session.submit(SecretStr('accept'))
        assert isinstance(interaction, BrowserAuthorizationAuthenticationInteraction)
        assert await session.poll() is None
        query = parse_qs(urlsplit(interaction.url).query)
        callback = f'{query["redirect_uri"][0]}?{urlencode({"code": "code", "state": query["state"][0]})}'
        completed = await session.submit(SecretStr(callback))

    assert (flow.id, flow.label) == ('browser', 'Browser login')
    assert warning == ConfirmationRequestedAuthenticationInteraction(message=CLAUDE_LOGIN_WARNING)
    assert interaction.manual_input == 'callback_url'
    assert completed == CompletedAuthenticationInteraction()
    assert await store.load() is not None


async def test_browser_flow_reports_a_pasted_redirect_with_a_wrong_state_as_rejected() -> None:
    store = MemoryClaudeTokenStore()
    async with open_claude_auth(FakeClaudeServer(), store) as auth, httpx2.AsyncClient(trust_env=False) as callbacks:
        session = await create_claude_browser_authentication_flow(auth=auth, http_client=callbacks).create_session()
        await session.start()
        interaction = await session.submit(SecretStr('accept'))
        redirect_uri = parse_qs(urlsplit(interaction.url).query)['redirect_uri'][0]
        with pytest.raises(ClaudeAuthError, match='does not match'):
            await session.submit(SecretStr('https://example.com/callback?code=x'))
        rejected = await session.submit(SecretStr(f'{redirect_uri}?code=code&state=wrong'))
        assert await session.poll() == rejected
        with pytest.raises(AuthenticationError, match='not waiting'):
            await session.submit(SecretStr('code'))

    assert rejected == FailedAuthenticationInteraction(reason='rejected')
    assert await store.load() is None


async def test_code_flow_shows_the_warning_then_exchanges_the_pasted_code() -> None:
    store = MemoryClaudeTokenStore()
    async with open_claude_auth(FakeClaudeServer(), store) as auth:
        flow = create_claude_code_authentication_flow(auth=auth)
        session = await flow.create_session()
        with pytest.raises(AuthenticationError, match='not waiting'):
            await session.submit(SecretStr('code'))
        assert isinstance(await session.start(), ConfirmationRequestedAuthenticationInteraction)
        interaction = await session.submit(SecretStr('accept'))
        assert isinstance(interaction, BrowserAuthorizationAuthenticationInteraction)
        state = parse_qs(urlsplit(interaction.url).query)['state'][0]
        completed = await session.submit(SecretStr(f'code#{state}'))
        binding = ClaudeCredentialBinding(auth=auth, store=store)
        connected = await binding.is_connected()
        await binding.disconnect()

    assert (flow.id, flow.label) == ('code', 'Paste code')
    assert interaction.manual_input == 'authorization_code'
    assert completed == CompletedAuthenticationInteraction()
    assert connected
    assert await store.load() is None


async def test_code_flow_rejects_a_pasted_code_with_another_state() -> None:
    store = MemoryClaudeTokenStore()
    async with open_claude_auth(FakeClaudeServer(), store) as auth:
        session = await create_claude_code_authentication_flow(auth=auth).create_session()
        await session.start()
        await session.submit(SecretStr('accept'))
        rejected = await session.submit(SecretStr('code#other-state'))

    assert rejected == FailedAuthenticationInteraction(reason='rejected')
    assert await store.load() is None


async def test_cancel_at_the_warning_opens_no_login_and_stores_nothing(mocker: MockerFixture) -> None:
    auth = cast(ClaudeAuth, mocker.Mock())
    auth.start_browser_login = mocker.AsyncMock()
    auth.start_code_login = mocker.AsyncMock()
    for flow in (
        create_claude_browser_authentication_flow(auth=auth, http_client=mocker.Mock()),
        create_claude_code_authentication_flow(auth=auth),
    ):
        session = await flow.create_session()
        await session.start()
        await session.cancel()
        assert await session.poll() == FailedAuthenticationInteraction(reason='cancelled')
        with pytest.raises(AuthenticationError, match='not waiting'):
            await session.submit(SecretStr('accept'))

    auth.start_browser_login.assert_not_awaited()
    auth.start_code_login.assert_not_awaited()


async def test_cancel_during_the_login_ends_it_as_cancelled() -> None:
    store = MemoryClaudeTokenStore()
    async with open_claude_auth(FakeClaudeServer(), store) as auth:
        session = await create_claude_code_authentication_flow(auth=auth).create_session()
        await session.start()
        await session.submit(SecretStr('accept'))
        await session.cancel()
        assert await session.poll() == FailedAuthenticationInteraction(reason='cancelled')
        next_login = await auth.start_code_login()
        await next_login.cancel()

    assert await store.load() is None
