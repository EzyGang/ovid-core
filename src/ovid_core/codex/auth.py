from __future__ import annotations

import asyncio
from urllib.parse import urlencode

from ovid_core.codex._device import _DeviceAuthorization, _DeviceLoginFlow
from ovid_core.codex._oauth import exchange_code, refresh_tokens
from ovid_core.codex.models import CodexOAuthConfig, CodexTokens
from ovid_core.codex.tokens import CODEX_ERRORS, KeyringCodexTokenStore
from ovid_core.errors import CodexAuthError
from ovid_core.oauth.login import BrowserLogin, OAuthLogin
from ovid_core.oauth.pkce import PkceSecrets
from ovid_core.oauth.service import OAuthService


_SCOPE = 'openid profile email offline_access api.connectors.read api.connectors.invoke'


class CodexAuth(OAuthService[CodexTokens, CodexOAuthConfig]):
    _errors = CODEX_ERRORS
    _config_type = CodexOAuthConfig
    _keyring_store_type = KeyringCodexTokenStore

    async def start_browser_login(self) -> CodexBrowserLogin:
        return await self._start_browser_login(
            CodexBrowserLogin, callback_path='/auth/callback', reject_state_mismatch=False
        )

    async def start_device_login(self) -> CodexDeviceLogin:
        async def create(revision: int) -> CodexDeviceLogin:
            flow = _DeviceLoginFlow(http_client=self._client, config=self._config)
            try:
                async with asyncio.timeout(self._config.login_timeout_seconds):
                    authorization = await flow.start()
            except TimeoutError:
                raise CodexAuthError('Codex device authorization timed out') from None
            return CodexDeviceLogin(auth=self, flow=flow, authorization=authorization, expected_revision=revision)

        return await self._start_login(create)

    def _build_authorization_url(self, redirect_uri: str, pkce: PkceSecrets) -> str:
        query = urlencode(
            {
                'response_type': 'code',
                'client_id': self._config.client_id,
                'redirect_uri': redirect_uri,
                'scope': _SCOPE,
                'code_challenge': pkce.code_challenge,
                'code_challenge_method': 'S256',
                'id_token_add_organizations': 'true',
                'codex_cli_simplified_flow': 'true',
                'state': pkce.state,
                'originator': 'ovid_core',
            }
        )

        return f'{self._config.issuer.rstrip("/")}/oauth/authorize?{query}'

    async def _exchange_code(self, *, code: str, redirect_uri: str, pkce: PkceSecrets) -> CodexTokens:
        return await exchange_code(
            self._client, self._config, code=code, redirect_uri=redirect_uri, code_verifier=pkce.code_verifier
        )

    async def _refresh_tokens(self, tokens: CodexTokens) -> CodexTokens:
        return await refresh_tokens(self._client, self._config, tokens)


class CodexBrowserLogin(BrowserLogin[CodexTokens]):
    pass


class CodexDeviceLogin(OAuthLogin[CodexTokens]):
    def __init__(
        self,
        *,
        auth: CodexAuth,
        flow: _DeviceLoginFlow,
        authorization: _DeviceAuthorization,
        expected_revision: int,
    ) -> None:
        super().__init__(auth=auth, name='device authorization', expected_revision=expected_revision)
        self._flow = flow
        self._authorization = authorization

    @property
    def verification_url(self) -> str:
        return self._authorization.verification_url

    @property
    def user_code(self) -> str:
        return self._authorization.user_code

    async def _obtain_tokens(self) -> CodexTokens:
        return await self._flow.complete(self._authorization)

    async def _close_source(self, success: bool | None) -> None:
        """Do nothing, because the login polls the provider and opens nothing on this machine."""
