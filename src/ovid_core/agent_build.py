from typing import TYPE_CHECKING, Literal

from pydantic import Field, PositiveInt

from ovid_core.capabilities.base import AgentCapabilityDescriptor, AgentExtensionSource, BaseCapability
from ovid_core.models import BaseModel
from ovid_core.observability import ObservabilityConfig
from ovid_core.policy import AgentRunPolicy
from ovid_core.read.handlers import FormatHandler, SchemeHandler
from ovid_core.routing.models import ModelRef, ModelRouteRef, NativeCompactionSupport, PromptCacheSupport, ResolvedModel
from ovid_core.services import AgentServices
from ovid_core.tools.models import AgentToolDescriptor, AgentToolsetDescriptor, ToolApproval


if TYPE_CHECKING:
    from ovid_core.agents import AgentDefinition


class AgentServiceDiagnostic(BaseModel):
    id: str = Field(min_length=1)
    api_version: int = Field(ge=1)
    name: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    features: tuple[str, ...]
    identity: str | None = None
    consumers: tuple[str, ...]


class AgentBuildContext(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    selected_model: str = Field(min_length=1)
    context_window: PositiveInt | None = None
    input_token_counting: bool = False
    native_web_search: bool = False
    native_web_fetch: bool = False
    image_input: bool = True
    prompt_cache: PromptCacheSupport | None = None
    native_compaction: NativeCompactionSupport | None = None
    capabilities: tuple[AgentCapabilityDescriptor, ...]
    tools: tuple[AgentToolDescriptor, ...]
    toolsets: tuple[AgentToolsetDescriptor, ...]
    services: tuple[AgentServiceDiagnostic, ...]
    resource_schemes: tuple[str, ...] = ()
    content_formats: tuple[str, ...] = ()


class AgentExtensionProvenance(BaseModel):
    kind: Literal['capability', 'tool', 'toolset', 'hook', 'instructions']
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)


class AgentConstructionDiagnostics(BaseModel):
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    requested: ModelRef | ModelRouteRef
    selected_model: str = Field(min_length=1)
    fallback_order: tuple[str, ...] = Field(min_length=1)
    context_window: PositiveInt | None = None
    policy: AgentRunPolicy
    observability: ObservabilityConfig
    tool_approval: ToolApproval | None = None
    extensions: tuple[AgentExtensionProvenance, ...]
    services: tuple[AgentServiceDiagnostic, ...] = ()


def build_agent_context[Deps, Output](
    definition: AgentDefinition[Deps, Output],
    *,
    resolved: ResolvedModel,
    sources: tuple[AgentExtensionSource, ...],
    app_schemes: tuple[SchemeHandler, ...],
    app_formats: tuple[FormatHandler, ...],
) -> AgentBuildContext:
    capabilities = tuple(zip(definition.capabilities, sources, strict=True))
    approval = definition.tool_approval
    descriptors = tuple(capability.build_descriptor(source=source) for capability, source in capabilities)
    tools: list[AgentToolDescriptor] = []
    toolsets: list[AgentToolsetDescriptor] = []
    owners = ((capability.id, capability.contributions) for capability in definition.capabilities)
    for source, owner in (*owners, ('caller', definition)):
        tools.extend(tool.build_descriptor(source=source, approval=approval) for tool in owner.tools)
        toolsets.extend(toolset.build_descriptor(source=source, approval=approval) for toolset in owner.toolsets)
    schemes = {handler.scheme for handler in (*app_schemes, *definition.resource_schemes)}
    formats = {handler.id for handler in (*app_formats, *definition.content_formats)}

    return AgentBuildContext(
        provider=resolved.provider,
        model=resolved.model,
        selected_model=resolved.selected_model,
        context_window=resolved.handle.context_window,
        input_token_counting=resolved.handle.capabilities.input_token_counting,
        native_web_search=resolved.handle.capabilities.native_web_search,
        native_web_fetch=resolved.handle.capabilities.native_web_fetch,
        image_input=resolved.handle.capabilities.image_input,
        prompt_cache=resolved.handle.capabilities.prompt_cache,
        native_compaction=resolved.handle.capabilities.native_compaction,
        capabilities=descriptors,
        tools=tuple(tools),
        toolsets=tuple(toolsets),
        services=_collect_service_diagnostics(capabilities, definition.services),
        resource_schemes=tuple(sorted(schemes.union(*(descriptor.resource_schemes for descriptor in descriptors)))),
        content_formats=tuple(sorted(formats.union(*(descriptor.content_formats for descriptor in descriptors)))),
    )


def _collect_service_diagnostics[Deps](
    capabilities: tuple[tuple[BaseCapability[Deps], AgentExtensionSource], ...],
    services: AgentServices,
) -> tuple[AgentServiceDiagnostic, ...]:
    requests = tuple(
        (capability.id, requirement.build_ref())
        for capability, _ in capabilities
        for requirement in capability.requirements
    )

    diagnostics: list[AgentServiceDiagnostic] = []
    for binding in services.bindings:
        ref = binding.ref
        consumers = tuple(
            consumer
            for consumer, requested in requests
            if services.contains(requested) and services.get_binding(requested) is binding
        )
        diagnostics.append(
            AgentServiceDiagnostic(
                id=ref.key.id,
                api_version=ref.key.api_version,
                name=ref.name,
                provider=binding.provider,
                features=tuple(sorted(binding.features)),
                identity=binding.identity,
                consumers=consumers,
            )
        )

    return tuple(diagnostics)


def build_diagnostics[Deps, Output](
    definition: AgentDefinition[Deps, Output],
    resolved: ResolvedModel,
    context: AgentBuildContext,
) -> AgentConstructionDiagnostics:
    extensions: list[AgentExtensionProvenance] = []
    if definition.instructions:
        extensions.append(AgentExtensionProvenance(kind='instructions', id='caller', source='caller'))

    capability_sources = {descriptor.id: descriptor.source for descriptor in context.capabilities}
    for capability in definition.capabilities:
        extensions.append(
            AgentExtensionProvenance(
                kind='capability',
                id=capability.id,
                source=capability_sources[capability.id],
            )
        )
        contributions = capability.contributions
        extensions.extend(
            AgentExtensionProvenance(kind='tool', id=tool.id, source=capability.id) for tool in contributions.tools
        )
        extensions.extend(
            AgentExtensionProvenance(kind='toolset', id=toolset.id, source=capability.id)
            for toolset in contributions.toolsets
        )
        extensions.extend(
            AgentExtensionProvenance(kind='hook', id=type(hook).__qualname__, source=capability.id)
            for hook in (*contributions.hooks, *contributions.agent_hooks)
        )

    extensions.extend(AgentExtensionProvenance(kind='tool', id=tool.id, source='caller') for tool in definition.tools)
    extensions.extend(
        AgentExtensionProvenance(kind='toolset', id=toolset.id, source='caller') for toolset in definition.toolsets
    )
    extensions.extend(
        AgentExtensionProvenance(kind='hook', id=type(hook).__qualname__, source='caller') for hook in definition.hooks
    )

    return AgentConstructionDiagnostics(
        provider=resolved.provider,
        model=resolved.model,
        requested=definition.model,
        selected_model=resolved.selected_model,
        fallback_order=resolved.fallback_order,
        context_window=resolved.handle.context_window,
        policy=definition.policy,
        observability=definition.observability,
        tool_approval=definition.tool_approval,
        extensions=tuple(extensions),
        services=context.services,
    )
