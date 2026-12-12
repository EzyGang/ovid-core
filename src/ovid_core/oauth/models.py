from typing import Literal

from pydantic import Field

from ovid_core.models import BaseModel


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
