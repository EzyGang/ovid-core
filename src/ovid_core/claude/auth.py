from __future__ import annotations

from urllib.parse import parse_qs, urlencode, urlsplit

from ovid_core.claude._oauth import exchange_code, refresh_tokens
from ovid_core.claude.models import ClaudeOAuthConfig, ClaudeTokens
from ovid_core.claude.tokens import CLAUDE_ERRORS, KeyringClaudeTokenStore
from ovid_core.oauth.callback import CodeSubmissions
from ovid_core.oauth.login import BrowserLogin, CodeLogin
from ovid_core.oauth.pkce import PkceSecrets
from ovid_core.oauth.service import OAuthService


class ClaudeAuth(OAuthService[ClaudeTokens, ClaudeOAuthConfig]):
    _errors = CLAUDE_ERRORS
    _keyring_service = 'ovid-core.claude'

    async def start_browser_login(self) -> ClaudeBrowserLogin:
        return await self._start_browser_login(
            ClaudeBrowserLogin, callback_path=self._config.callback_path, reject_state_mismatch=True
        )

    async def start_code_login(self) -> ClaudeCodeLogin:
        async def create(revision: int) -> ClaudeCodeLogin:
            return ClaudeCodeLogin(auth=self, expected_revision=revision)

        return await self._start_login(create)

    @classmethod
    def _get_default_config(cls) -> ClaudeOAuthConfig:
        return ClaudeOAuthConfig()

    @classmethod
    def _create_keyring_store(cls, *, service: str, account: str) -> KeyringClaudeTokenStore:
        return KeyringClaudeTokenStore(service=service, account=account)

    def _build_authorization_url(self, redirect_uri: str, pkce: PkceSecrets) -> str:
        query = urlencode(
            {
                'code': 'true',
                'client_id': self._config.client_id,
                'response_type': 'code',
                'redirect_uri': redirect_uri,
                'scope': ' '.join(self._config.scopes),
                'code_challenge': pkce.code_challenge,
                'code_challenge_method': 'S256',
                'state': pkce.state,
            }
        )

        return f'{self._config.authorize_url}?{query}'

    async def _exchange_code(self, *, code: str, redirect_uri: str, pkce: PkceSecrets) -> ClaudeTokens:
        return await exchange_code(self._client, self._config, code=code, redirect_uri=redirect_uri, pkce=pkce)

    async def _refresh_tokens(self, tokens: ClaudeTokens) -> ClaudeTokens:
        return await refresh_tokens(self._client, self._config, tokens)

    def _is_expiring_soon(self, tokens: ClaudeTokens) -> bool:
        return tokens.is_expiring_soon(self._config.refresh_window_seconds)

    def _is_expired(self, tokens: ClaudeTokens) -> bool:
        return tokens.is_expiring_soon(0)


class ClaudeBrowserLogin(BrowserLogin[ClaudeTokens]):
    pass


class ClaudeCodeLogin(CodeLogin[ClaudeTokens]):
    """Log in on a machine whose browser cannot reach a local port: the user pastes the code that Claude shows."""

    def __init__(self, *, auth: ClaudeAuth, expected_revision: int) -> None:
        pkce = PkceSecrets()
        redirect_uri = auth._config.manual_redirect_uri
        self._submissions = CodeSubmissions(errors=CLAUDE_ERRORS)
        self.authorization_url = auth._build_authorization_url(redirect_uri, pkce)
        super().__init__(
            auth=auth,
            source=self._submissions,
            redirect_uri=redirect_uri,
            pkce=pkce,
            name='code login',
            expected_revision=expected_revision,
        )

    async def submit(self, value: str) -> None:
        """Accept a redirect URL, a `code#state` value, a `code=` query or a bare code."""
        if self._finished:
            raise CLAUDE_ERRORS('login is not pending')
        code, state = _parse_pasted_code(value)
        if code is None:
            raise CLAUDE_ERRORS('code login needs an authorization code')
        if state is not None and not self._pkce.matches_state(state):
            self._submissions.fail(CLAUDE_ERRORS.build_rejected_error('code login was rejected'))
            return

        await self._submissions.submit(code)


def _parse_pasted_code(value: str) -> tuple[str | None, str | None]:
    text = value.strip()
    parsed = urlsplit(text)
    if parsed.scheme and parsed.netloc:
        return _parse_query_code(parsed.query)
    if '#' in text:
        code, _, state = text.partition('#')
        return code or None, state or None
    if 'code=' in text:
        return _parse_query_code(text)
    return text or None, None


def _parse_query_code(query: str) -> tuple[str | None, str | None]:
    values = parse_qs(query)

    return values.get('code', [None])[0], values.get('state', [None])[0]
