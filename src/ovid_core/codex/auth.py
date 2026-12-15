from __future__ import annotations

import asyncio
from urllib.parse import urlencode

from ovid_core.codex._device import _DeviceAuthorization, _DeviceLoginFlow
from ovid_core.codex._oauth import exchange_authorization_code
from ovid_core.codex.keyring import KeyringCodexTokenStore
from ovid_core.codex.models import CodexOAuthConfig, CodexTokens
from ovid_core.codex.tokens import CODEX_ERRORS, is_codex_token_expiring_soon, refresh_codex_tokens
from ovid_core.errors import CodexAuthError
from ovid_core.oauth.login import BrowserLogin, OAuthLogin
from ovid_core.oauth.pkce import PkceSecrets
from ovid_core.oauth.service import OAuthService


_SCOPE = 'openid profile email offline_access api.connectors.read api.connectors.invoke'


class CodexAuth(OAuthService[CodexTokens, CodexOAuthConfig]):
    _errors = CODEX_ERRORS
    _keyring_service = 'ovid-core.codex'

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

    @classmethod
    def _get_default_config(cls) -> CodexOAuthConfig:
        return CodexOAuthConfig()

    @classmethod
    def _create_keyring_store(cls, *, service: str, account: str) -> KeyringCodexTokenStore:
        return KeyringCodexTokenStore(service=service, account=account)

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
        verifier = pkce.code_verifier

        return await exchange_authorization_code(
            http_client=self._client, config=self._config, code=code, redirect_uri=redirect_uri, code_verifier=verifier
        )

    async def _refresh_tokens(self, tokens: CodexTokens) -> CodexTokens:
        return await refresh_codex_tokens(http_client=self._client, config=self._config, tokens=tokens)

    def _is_expiring_soon(self, tokens: CodexTokens) -> bool:
        return is_codex_token_expiring_soon(tokens.access_token, self._config.refresh_window_seconds)

    def _is_expired(self, tokens: CodexTokens) -> bool:
        return is_codex_token_expiring_soon(tokens.access_token, 0)


class CodexBrowserLogin(BrowserLogin[CodexTokens]):
    pass


class CodexDeviceLogin(OAuthLogin):
    def __init__(
        self,
        *,
        auth: CodexAuth,
        flow: _DeviceLoginFlow,
        authorization: _DeviceAuthorization,
        expected_revision: int,
    ) -> None:
        super().__init__(auth=auth, expected_revision=expected_revision)
        self._flow = flow
        self._authorization = authorization

    @property
    def verification_url(self) -> str:
        return self._authorization.verification_url

    @property
    def user_code(self) -> str:
        return self._authorization.user_code

    async def wait(self) -> None:
        self._begin_wait()
        try:
            async with asyncio.timeout(self._auth._config.login_timeout_seconds):
                tokens = await self._flow.complete(self._authorization)
                await self._auth._save(tokens, self)
        except TimeoutError:
            raise CodexAuthError('Codex device authorization timed out') from None
        except asyncio.CancelledError:
            if self._cancelled:
                raise CodexAuthError('Codex login was cancelled') from None
            raise
        finally:
            await self._finish()

    async def _finish(self) -> None:
        if self._finished:
            return

        self._finished = True
        await self._auth._release()
