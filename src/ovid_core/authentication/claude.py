import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Literal

import httpx2
from pydantic import SecretStr

from ovid_core.authentication.bindings import StoredCredentialBinding
from ovid_core.authentication.contracts import AuthenticationFlowSession, CredentialStore
from ovid_core.authentication.models import (
    AuthenticationInteraction,
    BrowserAuthorizationAuthenticationInteraction,
    ConfirmationRequestedAuthenticationInteraction,
    FailedAuthenticationInteraction,
)
from ovid_core.authentication.oauth import (
    cancel_login,
    deliver_callback,
    get_finished_interaction,
    get_task_interaction,
)
from ovid_core.claude import CLAUDE_LOGIN_WARNING, ClaudeAuth, ClaudeBrowserLogin, ClaudeCodeLogin, ClaudeTokens
from ovid_core.claude.tokens import CLAUDE_ERRORS
from ovid_core.errors import AuthenticationError


class ClaudeCredentialBinding(StoredCredentialBinding[ClaudeTokens]):
    def __init__(self, *, auth: ClaudeAuth, store: CredentialStore[ClaudeTokens]) -> None:
        super().__init__(store)
        self._auth = auth

    async def disconnect(self) -> None:
        await self._auth.logout()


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


class _ClaudeAuthenticationSession[Login: ClaudeBrowserLogin | ClaudeCodeLogin](ABC):
    """Show the login warning first, and start the login only after the user submits `accept`."""

    _manual_input: ClassVar[Literal['callback_url', 'authorization_code']]

    def __init__(self, *, auth: ClaudeAuth) -> None:
        self._auth = auth
        self._state: Literal['new', 'confirming', 'authorizing', 'cancelled'] = 'new'
        self._login: Login | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> AuthenticationInteraction:
        if self._state != 'new':
            raise AuthenticationError('Authentication session already started')
        self._state = 'confirming'
        return ConfirmationRequestedAuthenticationInteraction(message=CLAUDE_LOGIN_WARNING)

    async def poll(self) -> AuthenticationInteraction | None:
        if self._state == 'cancelled':
            return FailedAuthenticationInteraction(reason='cancelled')
        return get_task_interaction(self._task)

    async def submit(self, value: SecretStr) -> AuthenticationInteraction:
        if self._state == 'confirming':
            return await self._confirm(value.get_secret_value())
        login = self._login
        task = self._task
        if login is None or task is None or task.done() or self._state != 'authorizing':
            raise AuthenticationError('Authentication session is not waiting for input')

        await self._deliver(login, value.get_secret_value())
        await asyncio.wait({task})
        return get_finished_interaction(task)

    async def cancel(self) -> None:
        self._state = 'cancelled'
        await cancel_login(self._login, self._task)

    async def _confirm(self, value: str) -> AuthenticationInteraction:
        if value != 'accept':
            raise AuthenticationError('Submit accept to confirm the Claude login warning')

        login = await self._start_login()
        self._state = 'authorizing'
        self._login = login
        self._task = asyncio.create_task(login.wait())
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
