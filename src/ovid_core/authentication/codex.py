import httpx2
from pydantic import SecretStr

from ovid_core.authentication.bindings import LoginCredentialBinding
from ovid_core.authentication.contracts import AuthenticationFlowSession
from ovid_core.authentication.models import (
    AuthenticationInteraction,
    BrowserAuthorizationAuthenticationInteraction,
    CompletedAuthenticationInteraction,
    DeviceAuthorizationAuthenticationInteraction,
)
from ovid_core.authentication.oauth import LoginSession, deliver_callback
from ovid_core.codex import CodexAuth, CodexBrowserLogin, CodexDeviceLogin, CodexTokens
from ovid_core.errors import AuthenticationError


class CodexCredentialBinding(LoginCredentialBinding[CodexTokens]):
    pass


class CodexBrowserAuthenticationFlow:
    id: str = 'browser'
    label: str = 'Browser callback'

    def __init__(self, *, auth: CodexAuth, http_client: httpx2.AsyncClient) -> None:
        self._auth = auth
        self._http_client = http_client

    async def create_session(self) -> AuthenticationFlowSession:
        return _CodexBrowserAuthenticationSession(auth=self._auth, http_client=self._http_client)


class CodexDeviceAuthenticationFlow:
    id: str = 'device'
    label: str = 'Device code'

    def __init__(self, *, auth: CodexAuth) -> None:
        self._auth = auth

    async def create_session(self) -> AuthenticationFlowSession:
        return _CodexDeviceAuthenticationSession(auth=self._auth)


class _CodexBrowserAuthenticationSession(LoginSession[CodexBrowserLogin]):
    def __init__(self, *, auth: CodexAuth, http_client: httpx2.AsyncClient) -> None:
        super().__init__()
        self._auth = auth
        self._http_client = http_client

    async def start(self) -> AuthenticationInteraction:
        if self._active is not None:
            raise AuthenticationError('Authentication session already started')
        login = await self._auth.start_browser_login()
        self._wait_for(login)
        return BrowserAuthorizationAuthenticationInteraction(
            url=login.authorization_url,
            manual_input='callback_url',
        )

    async def submit(self, value: SecretStr) -> AuthenticationInteraction:
        if self._active is None:
            raise AuthenticationError('Authentication session is not waiting for input')
        login, task = self._active
        response = await deliver_callback(
            http_client=self._http_client,
            callback_url=value.get_secret_value(),
            redirect_uri=login.redirect_uri,
            errors=self._auth._errors,
        )
        if response.status_code != 200:
            raise AuthenticationError('Codex browser callback was rejected')
        await task
        return CompletedAuthenticationInteraction()


class _CodexDeviceAuthenticationSession(LoginSession[CodexDeviceLogin]):
    def __init__(self, *, auth: CodexAuth) -> None:
        super().__init__()
        self._auth = auth

    async def start(self) -> AuthenticationInteraction:
        if self._active is not None:
            raise AuthenticationError('Authentication session already started')
        login = await self._auth.start_device_login()
        self._wait_for(login)
        return DeviceAuthorizationAuthenticationInteraction(
            url=login.verification_url,
            user_code=login.user_code,
        )

    async def submit(self, value: SecretStr) -> AuthenticationInteraction:
        raise AuthenticationError('Device authentication does not accept input')
