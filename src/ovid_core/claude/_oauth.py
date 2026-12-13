import time

import httpx2
from pydantic import ValidationError

from ovid_core.claude.identity import DEFAULT_CLAUDE_CODE_VERSION
from ovid_core.claude.models import (
    ClaudeOAuthConfig,
    ClaudeTokens,
    _BootstrapAccount,
    _BootstrapResponse,
    _ClaudeAccount,
    _ClaudeCodeExchangeRequest,
    _ClaudeOAuthError,
    _ClaudeOrganization,
    _ClaudeRefreshRequest,
    _ClaudeTokenResponse,
)
from ovid_core.claude.tokens import CLAUDE_ERRORS
from ovid_core.errors import ClaudeAuthError
from ovid_core.oauth.errors import LoginEndedError
from ovid_core.oauth.pkce import PkceSecrets


_JSON_HEADERS = httpx2.Headers({'Content-Type': 'application/json'})
_ACCEPT = 'application/json, text/plain, */*'
_REFRESH_HEADERS = httpx2.Headers({'Content-Type': 'application/json', 'Accept': _ACCEPT, 'User-Agent': 'axios/1.15.2'})
_BOOTSTRAP_MODEL = 'claude-opus-4-8'
_LOGIN_ENDED = 'The Claude subscription login ended. Log in again.'
_KEPT_FIELDS = ('refresh_expires_at', 'account_id', 'email', 'organization_id', 'organization_name', 'scopes')


async def exchange_code(
    http_client: httpx2.AsyncClient, config: ClaudeOAuthConfig, *, code: str, redirect_uri: str, pkce: PkceSecrets
) -> ClaudeTokens:
    request = _ClaudeCodeExchangeRequest(
        client_id=config.client_id,
        code=code,
        state=pkce.state,
        redirect_uri=redirect_uri,
        code_verifier=pkce.code_verifier,
    )
    try:
        response = await http_client.post(config.token_url, content=request.model_dump_json(), headers=_JSON_HEADERS)
        if not response.is_success:
            raise CLAUDE_ERRORS(f'token exchange failed with status {response.status_code}')
        payload = _ClaudeTokenResponse.model_validate_json(response.content, extra='ignore')
    except httpx2.HTTPError, ValidationError:
        raise CLAUDE_ERRORS('token exchange failed') from None

    tokens = _build_tokens_from_response(payload)
    if tokens.account_id and tokens.email and tokens.organization_id:
        return tokens
    return await _merge_bootstrap_identity(http_client=http_client, config=config, tokens=tokens, organization=True)


async def refresh_tokens(
    http_client: httpx2.AsyncClient, config: ClaudeOAuthConfig, tokens: ClaudeTokens
) -> ClaudeTokens:
    request = _ClaudeRefreshRequest(
        client_id=config.client_id,
        refresh_token=tokens.refresh_token.get_secret_value(),
        scope=' '.join(config.refresh_scopes),
    )
    try:
        response = await _post_refresh(http_client=http_client, config=config, request=request)
        if _parse_oauth_error(response).error == 'invalid_scope':
            unscoped = request.model_copy(update={'scope': None})
            response = await _post_refresh(http_client=http_client, config=config, request=unscoped)
        _raise_refresh_failure(response)
        payload = _ClaudeTokenResponse.model_validate_json(response.content, extra='ignore')
    except httpx2.HTTPError, ValidationError:
        raise CLAUDE_ERRORS('token refresh failed') from None

    fresh = _build_tokens_from_response(payload)
    refreshed = fresh.model_copy(
        update={name: getattr(tokens, name) for name in _KEPT_FIELDS if not getattr(fresh, name)}
    )
    if refreshed.account_id and refreshed.email:
        return refreshed
    return await _merge_bootstrap_identity(http_client=http_client, config=config, tokens=refreshed, organization=False)


async def _post_refresh(
    *, http_client: httpx2.AsyncClient, config: ClaudeOAuthConfig, request: _ClaudeRefreshRequest
) -> httpx2.Response:
    body = request.model_dump_json(exclude_none=True)

    return await http_client.post(config.refresh_token_url, content=body, headers=_REFRESH_HEADERS)


def _raise_refresh_failure(response: httpx2.Response) -> None:
    if response.is_success:
        return

    error = _parse_oauth_error(response)
    if error.error == 'invalid_grant' and error.error_description != 'account_on_hold':
        raise LoginEndedError(ClaudeAuthError(_LOGIN_ENDED))
    raise CLAUDE_ERRORS(f'token refresh failed with status {response.status_code}')


def _parse_oauth_error(response: httpx2.Response) -> _ClaudeOAuthError:
    if response.status_code != 400:
        return _ClaudeOAuthError()
    try:
        return _ClaudeOAuthError.model_validate_json(response.content, extra='ignore')
    except ValidationError:
        return _ClaudeOAuthError()


def _build_tokens_from_response(payload: _ClaudeTokenResponse) -> ClaudeTokens:
    now = time.time()
    account = payload.account or _ClaudeAccount()
    organization = payload.organization or _ClaudeOrganization()
    refresh_expires_in = payload.refresh_token_expires_in

    return ClaudeTokens(
        access_token=payload.access_token,
        refresh_token=payload.refresh_token,
        expires_at=now + payload.expires_in,
        refresh_expires_at=None if refresh_expires_in is None else now + refresh_expires_in,
        account_id=account.uuid,
        email=account.email_address,
        organization_id=organization.uuid,
        organization_name=organization.name,
        scopes=tuple(payload.scope.split()),
    )


async def _merge_bootstrap_identity(
    *, http_client: httpx2.AsyncClient, config: ClaudeOAuthConfig, tokens: ClaudeTokens, organization: bool
) -> ClaudeTokens:
    identity = await _fetch_bootstrap_identity(http_client=http_client, config=config, tokens=tokens)
    update = {
        'account_id': tokens.account_id or identity.account_uuid,
        'email': tokens.email or identity.account_email,
    }
    if organization:
        update['organization_id'] = tokens.organization_id or identity.organization_uuid
        update['organization_name'] = tokens.organization_name or identity.organization_name

    return tokens.model_copy(update=update)


async def _fetch_bootstrap_identity(
    *, http_client: httpx2.AsyncClient, config: ClaudeOAuthConfig, tokens: ClaudeTokens
) -> _BootstrapAccount:
    headers = httpx2.Headers(
        {
            'Accept': _ACCEPT,
            'Authorization': f'Bearer {tokens.access_token.get_secret_value()}',
            'Content-Type': 'application/json',
            'User-Agent': f'claude-code/{DEFAULT_CLAUDE_CODE_VERSION}',
            'anthropic-beta': 'oauth-2025-04-20',
        }
    )
    try:
        response = await http_client.get(
            f'{config.api_base_url.rstrip("/")}/api/claude_cli/bootstrap',
            params=httpx2.QueryParams(entrypoint='cli', model=_BOOTSTRAP_MODEL),
            headers=headers,
        )
        response.raise_for_status()
        payload = _BootstrapResponse.model_validate_json(response.content, extra='ignore')
    except httpx2.HTTPError, ValidationError:
        return _BootstrapAccount()

    return payload.oauth_account or _BootstrapAccount()
