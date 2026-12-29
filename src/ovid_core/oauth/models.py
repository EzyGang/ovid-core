from abc import ABC, abstractmethod
from typing import Annotated, Literal

from pydantic import Field

from ovid_core.models import BaseModel


type CallbackPorts = Annotated[tuple[Annotated[int, Field(ge=0, le=65535)], ...], Field(min_length=1)]


class OAuthTokens(BaseModel, ABC):
    @abstractmethod
    def is_expiring_soon(self, window_seconds: float) -> bool: ...


class OAuthServiceConfig(BaseModel):
    callback_ports: CallbackPorts
    login_timeout_seconds: float = Field(default=900, gt=0)
    refresh_window_seconds: float = Field(default=300, ge=0)


class AuthorizationCodeRequest(BaseModel):
    grant_type: Literal['authorization_code'] = 'authorization_code'
    client_id: str = Field(min_length=1)
    code: str = Field(min_length=1, repr=False)
    redirect_uri: str = Field(min_length=1)
    code_verifier: str = Field(min_length=1, repr=False)


class RefreshTokenRequest(BaseModel):
    grant_type: Literal['refresh_token'] = 'refresh_token'
    client_id: str = Field(min_length=1)
    refresh_token: str = Field(min_length=1, repr=False)
