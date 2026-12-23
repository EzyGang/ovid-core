from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self, cast

from pydantic import Field, JsonValue, NonNegativeInt, SecretStr

from ovid_core.hooks.base import BaseToolHook
from ovid_core.models import BaseModel
from ovid_core.runtime.context import RunContext
from ovid_core.services import AgentServiceRequirement, AgentServices
from ovid_core.tools.base import BaseTool, BaseToolset


if TYPE_CHECKING:
    from ovid_core.read.handlers import FormatHandler, SchemeHandler


type AgentExtensionSource = Literal['caller', 'configuration']


class AgentCapabilityDescriptor(BaseModel):
    id: str = Field(min_length=1)
    description: str | None = None
    defer_loading: bool
    instructions: tuple[str, ...]
    dynamic_instructions: NonNegativeInt = 0
    resource_schemes: tuple[str, ...] = ()
    content_formats: tuple[str, ...] = ()
    source: AgentExtensionSource


class CapabilityModelSettings(BaseModel):
    values: dict[str, JsonValue] = Field(default_factory=dict)


type InstructionSource[Deps] = str | Callable[[RunContext[Deps]], str | None | Awaitable[str | None]]
type ModelSettingsSource[Deps] = CapabilityModelSettings | Callable[[RunContext[Deps]], CapabilityModelSettings | None]


@dataclass(frozen=True, slots=True)
class CapabilityContributions[Deps]:
    instructions: tuple[InstructionSource[Deps], ...] = ()
    tools: tuple[BaseTool[Deps, Any, Any], ...] = ()
    toolsets: tuple[BaseToolset[Deps], ...] = ()
    hooks: tuple[BaseToolHook[Deps], ...] = ()
    agent_hooks: tuple[BaseToolHook[Deps], ...] = ()
    model_settings: ModelSettingsSource[Deps] = CapabilityModelSettings()
    resource_schemes: tuple[SchemeHandler, ...] = ()
    content_formats: tuple[FormatHandler, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class BaseCapability[Deps]:
    id: str
    description: str | None = None
    defer_loading: bool = False
    contributions: CapabilityContributions[Deps] = CapabilityContributions()
    requirements: tuple[AgentServiceRequirement, ...] = ()

    def build_descriptor(self, *, source: AgentExtensionSource) -> AgentCapabilityDescriptor:
        contributions = self.contributions
        instructions = contributions.instructions
        static = tuple(instruction for instruction in instructions if isinstance(instruction, str))

        return AgentCapabilityDescriptor(
            id=self.id,
            description=self.description,
            defer_loading=self.defer_loading,
            instructions=static,
            dynamic_instructions=len(instructions) - len(static),
            resource_schemes=tuple(handler.scheme for handler in contributions.resource_schemes),
            content_formats=tuple(handler.id for handler in contributions.content_formats),
            source=source,
        )

    def validate_requirements(self, services: AgentServices) -> None:
        for requirement in self.requirements:
            services.validate(requirement, consumer=self.id)

    def bind(self, services: AgentServices) -> Self:
        self.validate_requirements(services)
        return self

    @classmethod
    def get_serialization_name(cls) -> str | None:
        """Return the configuration type name, or `None` to keep the type out of configuration."""
        return None

    @classmethod
    def from_spec(cls, **args: JsonValue | SecretStr) -> Self:
        # The constructor checks the configuration arguments at run time.
        return cast(Callable[..., Self], cls)(**args)
