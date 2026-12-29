import time

from pydantic import Field, SecretStr

from ovid_core.codex._jwt import decode_jwt_claims
from ovid_core.errors import CodexAuthError
from ovid_core.models import BaseModel
from ovid_core.oauth import TokenSnapshot
from ovid_core.oauth.models import CallbackPorts, OAuthServiceConfig, OAuthTokens


class CodexOAuthConfig(OAuthServiceConfig):
    issuer: str = Field(default='https://auth.openai.com', min_length=1)
    client_id: str = Field(default='app_EMoamEEZ73f0CkXaXp7hrann', min_length=1)
    backend_url: str = Field(default='https://chatgpt.com/backend-api/codex', min_length=1)
    callback_ports: CallbackPorts = (1455, 1457)


class CodexTokens(OAuthTokens):
    id_token: SecretStr = Field(repr=False)
    access_token: SecretStr = Field(repr=False)
    refresh_token: SecretStr = Field(repr=False)

    def is_expiring_soon(self, window_seconds: float) -> bool:
        expiration = decode_jwt_claims(self.access_token).get('exp')
        if not isinstance(expiration, int) or isinstance(expiration, bool):
            raise CodexAuthError('Codex access token does not contain an expiration')

        return expiration <= time.time() + window_seconds


CodexTokenSnapshot = TokenSnapshot[CodexTokens]


class _UserCodeRequest(BaseModel):
    client_id: str = Field(min_length=1)


class _DeviceTokenRequest(BaseModel):
    device_auth_id: str = Field(min_length=1, repr=False)
    user_code: str = Field(min_length=1, repr=False)


class _UserCodeResponse(BaseModel):
    device_auth_id: str = Field(min_length=1)
    user_code: str = Field(min_length=1)
    interval: str | float | int


class _DeviceTokenResponse(BaseModel):
    authorization_code: str = Field(min_length=1)
    code_verifier: str = Field(min_length=1)


class _OAuthTokenResponse(BaseModel):
    id_token: SecretStr
    access_token: SecretStr
    refresh_token: SecretStr


class _RefreshResponse(BaseModel):
    id_token: SecretStr | None = None
    access_token: SecretStr | None = None
    refresh_token: SecretStr | None = None
