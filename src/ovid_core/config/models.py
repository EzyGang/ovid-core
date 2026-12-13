from typing import Annotated, Literal

from pydantic import Field, JsonValue, StringConstraints, model_validator

from ovid_core.credentials.models import CredentialRef
from ovid_core.mcp.models import MCPServerConfig
from ovid_core.models import BaseModel


type ConfigName = Annotated[str, StringConstraints(min_length=1)]


class ModelConfig(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()
    concurrency_limit: int | None = Field(default=None, ge=1)
    settings: dict[str, JsonValue] = Field(default_factory=dict)
    image_input: bool | None = None


class RouteConfig(BaseModel):
    models: tuple[str, ...] = Field(min_length=1)


class RunPolicyConfig(BaseModel):
    request_limit: int | None = Field(default=None, ge=1)
    tool_call_limit: int | None = Field(default=None, ge=1)
    timeout_seconds: float | None = Field(default=None, gt=0)


class PluginConfig(BaseModel):
    enabled: bool = True
    config: dict[str, JsonValue] = Field(default_factory=dict)
    contributions: tuple[str, ...] | None = None


class CapabilitySpecConfig(BaseModel):
    type: ConfigName
    args: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode='before')
    @classmethod
    def expand_type_name(cls, value: JsonValue) -> JsonValue:
        return {'type': value} if isinstance(value, str) else value


class OvidConfig(BaseModel):
    schema_version: Literal[1] = 1
    models: dict[ConfigName, ModelConfig] = Field(default_factory=dict)
    routes: dict[ConfigName, RouteConfig] = Field(default_factory=dict)
    credentials: dict[ConfigName, CredentialRef] = Field(default_factory=dict)
    mcp_servers: tuple[MCPServerConfig, ...] = ()
    capabilities: tuple[CapabilitySpecConfig, ...] = ()
    run_policy: RunPolicyConfig = Field(default_factory=RunPolicyConfig)
    plugins: dict[ConfigName, PluginConfig] = Field(default_factory=dict)
    plugin_allowlist: tuple[str, ...] | None = None
