from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import AnyHttpUrl, Field, JsonValue, model_validator

from ovid_core.credentials.models import CredentialRef
from ovid_core.models import BaseModel


class MCPValues(BaseModel):
    plain: dict[str, str] = Field(default_factory=dict)
    credentials: dict[str, CredentialRef] = Field(default_factory=dict)

    @model_validator(mode='after')
    def reject_overlapping_names(self) -> Self:
        overlap = self.plain.keys() & self.credentials.keys()

        if overlap:
            names = ', '.join(sorted(overlap))
            raise ValueError(f'MCP values cannot define plain and credential values for: {names}')

        return self


class MCPStdioTransportConfig(BaseModel):
    kind: Literal['stdio'] = 'stdio'
    command: str = Field(min_length=1)
    args: tuple[str, ...] = ()
    cwd: Path | None = None
    environment: MCPValues = MCPValues()


class MCPOAuthConfig(BaseModel):
    client_id: str | None = Field(default=None, min_length=1)
    client_secret: CredentialRef | None = None
    scopes: tuple[str, ...] = ()
    callback_port: int | None = Field(default=None, ge=1, le=65535)
    client_name: str = Field(default='Ovid', min_length=1)


class MCPHTTPTransportConfig(BaseModel):
    kind: Literal['http'] = 'http'
    url: AnyHttpUrl
    headers: MCPValues = MCPValues()
    oauth: MCPOAuthConfig = MCPOAuthConfig()

    @property
    def uses_oauth(self) -> bool:
        names = (*self.headers.plain, *self.headers.credentials)
        return all(name.lower() != 'authorization' for name in names)


type MCPTransportConfig = Annotated[
    MCPStdioTransportConfig | MCPHTTPTransportConfig,
    Field(discriminator='kind'),
]

type MCPExposure = Literal['direct', 'deferred', 'code', 'hidden']


class MCPServerConfig(BaseModel):
    id: str = Field(min_length=1)
    transport: MCPTransportConfig
    include_tools: tuple[str, ...] | None = None
    namespace: str | None = Field(default=None, min_length=1)
    include_instructions: bool = True
    exposure: MCPExposure = 'direct'
    description: str | None = None

    @model_validator(mode='before')
    @classmethod
    def reject_defer_loading(cls, data: JsonValue) -> JsonValue:
        if isinstance(data, dict) and 'defer_loading' in data:
            raise ValueError('The MCP server setting defer_loading is removed. Set exposure to "direct" or "deferred".')

        return data


class MCPServerInspection(BaseModel):
    id: str = Field(min_length=1)
    tools: tuple[str, ...]
