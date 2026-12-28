from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Self

from ovid_core.agent_build import AgentBuildContext
from ovid_core.capabilities.base import BaseCapability, InstructionSource
from ovid_core.hooks.base import BaseToolHook
from ovid_core.observability import ObservabilityConfig
from ovid_core.permissions.policy import PermissionPolicy
from ovid_core.policy import AgentRunPolicy
from ovid_core.read.handlers import FormatHandler, SchemeHandler
from ovid_core.redaction import SecretRedactor
from ovid_core.routing.models import ModelRef, ModelRouteRef, ResolvedModel
from ovid_core.services import AgentServices
from ovid_core.tools.base import BaseTool, BaseToolset
from ovid_core.tools.models import ToolApproval


type AgentModelSelector = ModelRef | ModelRouteRef


@dataclass(frozen=True, slots=True)
class AgentDefinition[Deps, Output]:
    model: AgentModelSelector
    deps_type: type[Deps]
    output_type: type[Output]
    instructions: tuple[InstructionSource[Deps], ...] = ()
    capabilities: tuple[BaseCapability[Deps], ...] = ()
    tools: tuple[BaseTool[Deps, Any, Any], ...] = ()
    toolsets: tuple[BaseToolset[Deps], ...] = ()
    tool_approval: ToolApproval | None = None
    hooks: tuple[BaseToolHook[Deps], ...] = ()
    permissions: PermissionPolicy | None = None
    """Decide about each call after its hooks. Without it, only the `ToolApproval` of each tool asks."""
    policy: AgentRunPolicy = AgentRunPolicy()
    observability: ObservabilityConfig = ObservabilityConfig()
    services: AgentServices = AgentServices()
    resource_schemes: tuple[SchemeHandler, ...] = ()
    content_formats: tuple[FormatHandler, ...] = ()
    resource_prefer: Mapping[str, str] = field(default_factory=dict)
    """Map a scheme, a media type, or an extension to the handler ID that serves it when two handlers claim it."""
    redactor: SecretRedactor | None = None
    """Replace known secrets in each text that leaves a run, except in the text that the model wrote for itself."""


@dataclass(frozen=True, slots=True)
class PreparedAgentDefinition[Deps, Output]:
    definition: AgentDefinition[Deps, Output]
    context: AgentBuildContext
    _resolved: ResolvedModel

    def with_instructions(self, instructions: tuple[InstructionSource[Deps], ...]) -> Self:
        return replace(self, definition=replace(self.definition, instructions=instructions))

    def with_policy(self, policy: AgentRunPolicy) -> Self:
        return replace(self, definition=replace(self.definition, policy=policy))
