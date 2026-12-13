import time
from typing import Annotated

from pydantic import Field, SecretStr

from ovid_core.models import BaseModel
from ovid_core.oauth import TokenSnapshot
from ovid_core.oauth.models import AuthorizationCodeRequest, RefreshTokenRequest


_LOGIN_SCOPES = (
    'org:create_api_key',
    'user:profile',
    'user:inference',
    'user:sessions:claude_code',
    'user:mcp_servers',
    'user:file_upload',
)
_REFRESH_SCOPES = (
    'user:profile',
    'user:inference',
    'user:sessions:claude_code',
    'user:mcp_servers',
    'user:file_upload',
    'user:plugins',
)

CLAUDE_LOGIN_WARNING = (
    'This login presents Ovid to Anthropic as Claude Code. '
    "This use can break Anthropic's terms of use. "
    'Anthropic can block the login or act against your account. '
    'Submit "accept" to continue.'
)


class ClaudeOAuthConfig(BaseModel):
    authorize_url: str = Field(default='https://claude.ai/oauth/authorize', min_length=1)
    token_url: str = Field(default='https://api.anthropic.com/v1/oauth/token', min_length=1)
    refresh_token_url: str = Field(default='https://platform.claude.com/v1/oauth/token', min_length=1)
    client_id: str = Field(default='9d1c250a-e61b-44d9-88ed-5944d1962f5e', min_length=1)
    scopes: tuple[str, ...] = Field(default=_LOGIN_SCOPES, min_length=1)
    refresh_scopes: tuple[str, ...] = Field(default=_REFRESH_SCOPES, min_length=1)
    callback_ports: tuple[Annotated[int, Field(ge=0, le=65535)], ...] = Field(default=(54545, 0), min_length=1)
    callback_path: str = Field(default='/callback', pattern='^/')
    manual_redirect_uri: str = Field(default='https://platform.claude.com/oauth/code/callback', min_length=1)
    api_base_url: str = Field(default='https://api.anthropic.com', min_length=1)
    login_timeout_seconds: float = Field(default=900, gt=0)
    refresh_window_seconds: float = Field(default=300, ge=0)


class ClaudeTokens(BaseModel):
    access_token: SecretStr = Field(repr=False)
    refresh_token: SecretStr = Field(repr=False)
    expires_at: float
    refresh_expires_at: float | None = None
    account_id: str | None = None
    email: str | None = None
    organization_id: str | None = None
    organization_name: str | None = None
    scopes: tuple[str, ...] = ()

    def is_expiring_soon(self, window_seconds: float) -> bool:
        return self.expires_at <= time.time() + window_seconds


ClaudeTokenSnapshot = TokenSnapshot[ClaudeTokens]


class _ClaudeAccount(BaseModel):
    uuid: str | None = None
    email_address: str | None = None


class _ClaudeOrganization(BaseModel):
    uuid: str | None = None
    name: str | None = None


class _ClaudeTokenResponse(BaseModel):
    access_token: SecretStr
    refresh_token: SecretStr
    expires_in: float = Field(gt=0)
    refresh_token_expires_in: float | None = None
    account: _ClaudeAccount | None = None
    organization: _ClaudeOrganization | None = None
    scope: str = ''


class _ClaudeCodeExchangeRequest(AuthorizationCodeRequest):
    state: str = Field(min_length=1, repr=False)


class _ClaudeRefreshRequest(RefreshTokenRequest):
    scope: str | None = None


class _ClaudeOAuthError(BaseModel):
    error: str = ''
    error_description: str = ''


class _BootstrapAccount(BaseModel):
    account_uuid: str | None = None
    account_email: str | None = None
    organization_uuid: str | None = None
    organization_name: str | None = None


class _BootstrapResponse(BaseModel):
    oauth_account: _BootstrapAccount | None = None
