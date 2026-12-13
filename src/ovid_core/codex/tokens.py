import base64
import binascii
import time
from collections.abc import Mapping
from typing import Protocol

import httpx2
from pydantic import JsonValue, SecretStr, TypeAdapter, ValidationError

from ovid_core.codex.models import CodexOAuthConfig, CodexTokens
from ovid_core.errors import CodexAuthError
from ovid_core.models import BaseModel
from ovid_core.oauth import MemoryTokenStore, TokenStore
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.models import RefreshTokenRequest


CODEX_ERRORS = OAuthErrors(label='Codex', error_type=CodexAuthError, rejected_type=CodexAuthError)
_JSON_OBJECT_ADAPTER = TypeAdapter(dict[str, JsonValue])
_AUTH_CLAIM = 'https://api.openai.com/auth'
_JSON_HEADERS = httpx2.Headers({'Content-Type': 'application/json'})


class CodexTokenStore(TokenStore[CodexTokens], Protocol):
    pass


class MemoryCodexTokenStore(MemoryTokenStore[CodexTokens]):
    pass


class _RefreshResponse(BaseModel):
    id_token: SecretStr | None = None
    access_token: SecretStr | None = None
    refresh_token: SecretStr | None = None


async def refresh_codex_tokens(
    *, http_client: httpx2.AsyncClient, config: CodexOAuthConfig, tokens: CodexTokens
) -> CodexTokens:
    try:
        request = RefreshTokenRequest(
            client_id=config.client_id,
            refresh_token=tokens.refresh_token.get_secret_value(),
        )
        response = await http_client.post(
            f'{config.issuer.rstrip("/")}/oauth/token',
            content=request.model_dump_json(),
            headers=_JSON_HEADERS,
        )
        if not response.is_success:
            raise CodexAuthError(f'Codex token refresh failed with status {response.status_code}')
        refreshed = _RefreshResponse.model_validate_json(response.content, extra='ignore')
    except httpx2.HTTPError, ValidationError:
        raise CodexAuthError('Codex token refresh failed') from None

    return CodexTokens(
        id_token=refreshed.id_token or tokens.id_token,
        access_token=refreshed.access_token or tokens.access_token,
        refresh_token=refreshed.refresh_token or tokens.refresh_token,
    )


def get_codex_account_id(tokens: CodexTokens) -> str:
    claims = _decode_jwt_claims(tokens.id_token)
    auth = claims.get(_AUTH_CLAIM)
    if not isinstance(auth, Mapping):
        raise CodexAuthError('Codex identity token does not contain an account')

    account_id = auth.get('chatgpt_account_id')
    if not isinstance(account_id, str) or not account_id:
        raise CodexAuthError('Codex identity token does not contain an account')

    return account_id


def is_codex_token_expiring_soon(token: SecretStr, refresh_window_seconds: float) -> bool:
    claims = _decode_jwt_claims(token)
    expiration = claims.get('exp')
    if not isinstance(expiration, int) or isinstance(expiration, bool):
        raise CodexAuthError('Codex access token does not contain an expiration')

    return expiration <= time.time() + refresh_window_seconds


def _decode_jwt_claims(token: SecretStr) -> dict[str, JsonValue]:
    try:
        payload = token.get_secret_value().split('.')[1]
        decoded = base64.urlsafe_b64decode(f'{payload}{"=" * (-len(payload) % 4)}')

        return _JSON_OBJECT_ADAPTER.validate_json(decoded)
    except binascii.Error, IndexError, ValueError, ValidationError:
        raise CodexAuthError('Codex token is malformed') from None
