from typing import Annotated, Literal

from pydantic import Field, SecretStr

from ovid_core.models import BaseModel, UUIDRootModel


type AuthenticationState = Literal['connected', 'disconnected', 'pending', 'failed', 'rejected']
type AuthenticationInputKind = Literal['api_key', 'callback_url', 'authorization_code', 'confirmation']
type AuthenticationProgressStage = Literal['starting', 'waiting', 'exchanging']
type AuthenticationFailureKind = Literal[
    'rejected',
    'timeout',
    'provider_error',
    'invalid_response',
    'cancelled',
    'unknown',
]


class AuthenticationSessionId(UUIDRootModel):
    pass


class AuthenticationFlowDescriptor(BaseModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)


class ProviderAuthentication(BaseModel):
    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    state: AuthenticationState
    flows: tuple[AuthenticationFlowDescriptor, ...] = Field(min_length=1)


class AuthenticationStatus(BaseModel):
    configured: bool
    providers: tuple[ProviderAuthentication, ...] = Field(min_length=1)


class InputRequestedAuthenticationInteraction(BaseModel):
    kind: Literal['input_requested'] = 'input_requested'
    input_kind: AuthenticationInputKind
    secret: bool = True
    optional: bool = False


class BrowserAuthorizationAuthenticationInteraction(BaseModel):
    kind: Literal['browser_authorization'] = 'browser_authorization'
    url: str = Field(min_length=1)
    manual_input: Literal['callback_url', 'authorization_code'] | None = None


class DeviceAuthorizationAuthenticationInteraction(BaseModel):
    kind: Literal['device_authorization'] = 'device_authorization'
    url: str = Field(min_length=1)
    user_code: str = Field(min_length=1)


class ConfirmationRequestedAuthenticationInteraction(BaseModel):
    kind: Literal['confirmation_requested'] = 'confirmation_requested'
    message: str = Field(min_length=1)


class ProgressAuthenticationInteraction(BaseModel):
    kind: Literal['progress'] = 'progress'
    stage: AuthenticationProgressStage


class CompletedAuthenticationInteraction(BaseModel):
    kind: Literal['completed'] = 'completed'


class FailedAuthenticationInteraction(BaseModel):
    kind: Literal['failed'] = 'failed'
    reason: AuthenticationFailureKind


type AuthenticationInteraction = Annotated[
    InputRequestedAuthenticationInteraction
    | BrowserAuthorizationAuthenticationInteraction
    | DeviceAuthorizationAuthenticationInteraction
    | ConfirmationRequestedAuthenticationInteraction
    | ProgressAuthenticationInteraction
    | CompletedAuthenticationInteraction
    | FailedAuthenticationInteraction,
    Field(discriminator='kind'),
]


class AuthenticationSessionStarted(BaseModel):
    session_id: AuthenticationSessionId
    interaction: AuthenticationInteraction


class AuthenticationSessionUpdate(BaseModel):
    interaction: AuthenticationInteraction | None = None


class StartAuthenticationRequest(BaseModel):
    provider: str = Field(min_length=1)
    flow: str = Field(min_length=1)


class AuthenticationSessionRequest(BaseModel):
    session_id: AuthenticationSessionId


class SubmitAuthenticationRequest(AuthenticationSessionRequest):
    value: SecretStr


class ProviderRequest(BaseModel):
    provider: str = Field(min_length=1)


class AuthenticationResult(BaseModel):
    status: AuthenticationStatus
