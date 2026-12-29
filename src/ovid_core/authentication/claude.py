import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

import httpx2
from pydantic import SecretStr

from ovid_core.authentication.bindings import LoginCredentialBinding
from ovid_core.authentication.contracts import AuthenticationFlowSession
from ovid_core.authentication.models import (
    AuthenticationInteraction,
    BrowserAuthorizationAuthenticationInteraction,
    ConfirmationRequestedAuthenticationInteraction,
    FailedAuthenticationInteraction,
)
from ovid_core.authentication.oauth import LoginSession, deliver_callback, get_finished_interaction
from ovid_core.claude import CLAUDE_LOGIN_WARNING, ClaudeAuth, ClaudeBrowserLogin, ClaudeCodeLogin, ClaudeTokens
from ovid_core.claude.tokens import CLAUDE_ERRORS
from ovid_core.errors import AuthenticationError


class ClaudeCredentialBinding(LoginCredentialBinding[ClaudeTokens]):
    pass


@dataclass(slots=True)
class ClaudeAuthenticationFlow:
    id: str
    label: str
    session: Callable[[], AuthenticationFlowSession]

    async def create_session(self) -> AuthenticationFlowSession:
        return self.session()


def create_claude_browser_authentication_flow(
    *, auth: ClaudeAuth, http_client: httpx2.AsyncClient
) -> ClaudeAuthenticationFlow:
    return ClaudeAuthenticationFlow(
        id='browser',
        label='Browser login',
        session=lambda: _ClaudeBrowserAuthenticationSession(auth=auth, http_client=http_client),
    )


def create_claude_code_authentication_flow(*, auth: ClaudeAuth) -> ClaudeAuthenticationFlow:
    return ClaudeAuthenticationFlow(
        id='code',
        label='Paste code',
        session=lambda: _ClaudeCodeAuthenticationSession(auth=auth),
    )


class _ClaudeAuthenticationSession[Login: ClaudeBrowserLogin | ClaudeCodeLogin](LoginSession[Login], ABC):
    _manual_input: ClassVar[Literal['callback_url', 'authorization_code']]

    def __init__(self, *, auth: ClaudeAuth) -> None:
        super().__init__()
        self._auth = auth
        self._state: Literal['new', 'confirming', 'authorizing', 'cancelled'] = 'new'

    async def start(self) -> AuthenticationInteraction:
        if self._state != 'new':
            raise AuthenticationError('Authentication session already started')
        self._state = 'confirming'
        return ConfirmationRequestedAuthenticationInteraction(message=CLAUDE_LOGIN_WARNING)

    async def poll(self) -> AuthenticationInteraction | None:
        if self._state == 'cancelled':
            return FailedAuthenticationInteraction(reason='cancelled')
        return await super().poll()

    async def submit(self, value: SecretStr) -> AuthenticationInteraction:
        if self._state == 'confirming':
            return await self._confirm(value.get_secret_value())
        if self._active is None or self._active[1].done() or self._state != 'authorizing':
            raise AuthenticationError('Authentication session is not waiting for input')

        login, task = self._active
        await self._deliver(login, value.get_secret_value())
        await asyncio.wait({task})
        return get_finished_interaction(task)

    async def cancel(self) -> None:
        self._state = 'cancelled'
        await super().cancel()

    async def _confirm(self, value: str) -> AuthenticationInteraction:
        if value != 'accept':
            raise AuthenticationError('Submit accept to confirm the Claude login warning')

        login = await self._start_login()
        self._state = 'authorizing'
        self._wait_for(login)
        return BrowserAuthorizationAuthenticationInteraction(
            url=login.authorization_url, manual_input=self._manual_input
        )

    @abstractmethod
    async def _start_login(self) -> Login: ...

    @abstractmethod
    async def _deliver(self, login: Login, value: str) -> None: ...


class _ClaudeBrowserAuthenticationSession(_ClaudeAuthenticationSession[ClaudeBrowserLogin]):
    _manual_input = 'callback_url'

    def __init__(self, *, auth: ClaudeAuth, http_client: httpx2.AsyncClient) -> None:
        super().__init__(auth=auth)
        self._http_client = http_client

    async def _start_login(self) -> ClaudeBrowserLogin:
        return await self._auth.start_browser_login()

    async def _deliver(self, login: ClaudeBrowserLogin, value: str) -> None:
        await deliver_callback(
            http_client=self._http_client,
            callback_url=value,
            redirect_uri=login.redirect_uri,
            errors=CLAUDE_ERRORS,
        )


class _ClaudeCodeAuthenticationSession(_ClaudeAuthenticationSession[ClaudeCodeLogin]):
    _manual_input = 'authorization_code'

    async def _start_login(self) -> ClaudeCodeLogin:
        return await self._auth.start_code_login()

    async def _deliver(self, login: ClaudeCodeLogin, value: str) -> None:
        await login.submit(value)
