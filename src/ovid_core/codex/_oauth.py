import httpx2
from pydantic import ValidationError

from ovid_core.codex.models import CodexOAuthConfig, CodexTokens, _OAuthTokenResponse, _RefreshResponse
from ovid_core.codex.tokens import CODEX_ERRORS
from ovid_core.errors import CodexAuthError
from ovid_core.oauth.models import AuthorizationCodeRequest, RefreshTokenRequest


_FORM_HEADERS = httpx2.Headers({'Content-Type': 'application/x-www-form-urlencoded'})
_JSON_HEADERS = httpx2.Headers({'Content-Type': 'application/json'})


async def exchange_code(
    http_client: httpx2.AsyncClient, config: CodexOAuthConfig, *, code: str, redirect_uri: str, code_verifier: str
) -> CodexTokens:
    try:
        request = AuthorizationCodeRequest(
            code=code,
            redirect_uri=redirect_uri,
            client_id=config.client_id,
            code_verifier=code_verifier,
        )
        response = await http_client.post(
            _get_token_url(config), data=request.model_dump(mode='json'), headers=_FORM_HEADERS
        )
        if not response.is_success:
            raise CodexAuthError(f'Codex token exchange failed with status {response.status_code}')
        payload = _OAuthTokenResponse.model_validate_json(response.content, extra='ignore')
    except httpx2.HTTPError, ValidationError:
        raise CodexAuthError('Codex token exchange failed') from None

    return CodexTokens(
        id_token=payload.id_token,
        access_token=payload.access_token,
        refresh_token=payload.refresh_token,
    )


async def refresh_tokens(http_client: httpx2.AsyncClient, config: CodexOAuthConfig, tokens: CodexTokens) -> CodexTokens:
    try:
        request = RefreshTokenRequest(
            client_id=config.client_id,
            refresh_token=tokens.refresh_token.get_secret_value(),
        )
        response = await http_client.post(
            _get_token_url(config), content=request.model_dump_json(), headers=_JSON_HEADERS
        )
        if not response.is_success:
            raise CODEX_ERRORS.build_refresh_error(response.status_code)
        refreshed = _RefreshResponse.model_validate_json(response.content, extra='ignore')
    except httpx2.HTTPError, ValidationError:
        raise CODEX_ERRORS.build_refresh_error() from None

    return CodexTokens(
        id_token=refreshed.id_token or tokens.id_token,
        access_token=refreshed.access_token or tokens.access_token,
        refresh_token=refreshed.refresh_token or tokens.refresh_token,
    )


def _get_token_url(config: CodexOAuthConfig) -> str:
    return f'{config.issuer.rstrip("/")}/oauth/token'
