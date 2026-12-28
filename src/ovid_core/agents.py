import asyncio
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, cast

from ovid_core.agent_build import build_agent_context, build_diagnostics
from ovid_core.agent_definition import AgentDefinition as AgentDefinition
from ovid_core.agent_definition import AgentModelSelector as AgentModelSelector
from ovid_core.agent_definition import PreparedAgentDefinition as PreparedAgentDefinition
from ovid_core.agent_runtime import AgentCompiler as AgentCompiler
from ovid_core.agent_runtime import AgentRuntime as AgentRuntime
from ovid_core.agent_runtime import AgentStream as AgentStream
from ovid_core.agent_runtime import OvidAgent as OvidAgent
from ovid_core.agent_runtime import PendingContent as PendingContent
from ovid_core.capabilities.base import AgentExtensionSource, BaseCapability
from ovid_core.capabilities.specs import CapabilityTypeRegistry
from ovid_core.compaction.capability import CompactionCapability
from ovid_core.config.models import OvidConfig
from ovid_core.credentials.resolvers import CredentialResolver, ProviderAPIKeyResolver
from ovid_core.mcp.capability import MCPServerCapability, create_mcp_capability
from ovid_core.mcp.models import MCPHTTPTransportConfig, MCPServerConfig
from ovid_core.mcp.oauth import MCPOAuthRecord
from ovid_core.mcp.resources import MCPResourcesCapability
from ovid_core.oauth.store import TokenStore
from ovid_core.read.capability import ReadCapability
from ovid_core.read.handlers import FormatHandler, SchemeHandler
from ovid_core.read.models import ResourceLimits
from ovid_core.read.router import ResourceRouter
from ovid_core.routing.factory import ModelFactory
from ovid_core.routing.models import ModelRef
from ovid_core.routing.router import ModelRouter


class AgentFactory:
    def __init__(
        self,
        *,
        config: OvidConfig,
        model_factory: ModelFactory | None = None,
        compiler: AgentCompiler | None = None,
        provider_api_key: ProviderAPIKeyResolver | None = None,
        credential_resolver: CredentialResolver | None = None,
        capability_types: Sequence[type[BaseCapability[Any]]] = (),
        resource_schemes: Sequence[SchemeHandler] = (),
        content_formats: Sequence[FormatHandler] = (),
        mcp_token_stores: Callable[[MCPServerConfig], TokenStore[MCPOAuthRecord]] | None = None,
    ) -> None:
        if model_factory is None:
            from ovid_core.adapters.pydantic_ai.models import DefaultModelFactory

            model_factory = DefaultModelFactory(provider_api_key=provider_api_key)
        elif provider_api_key is not None:
            raise ValueError('provider_api_key is only valid with the default model factory')

        if compiler is None:
            from ovid_core.adapters.pydantic_ai.agents import DefaultAgentCompiler

            compiler = DefaultAgentCompiler()

        self._router = ModelRouter(config=config, factory=model_factory)
        self._compiler = compiler
        self._mcp_configs = config.mcp_servers
        self._capability_specs = config.capabilities
        self._capability_types = CapabilityTypeRegistry(capability_types)
        self._credentials = config.credentials
        self._credential_resolver = credential_resolver
        self._configured: tuple[BaseCapability[Any], ...] | None = None
        self._configured_lock = asyncio.Lock()
        self._resource_schemes = tuple(resource_schemes)
        self._content_formats = tuple(content_formats)
        self._mcp_token_stores = mcp_token_stores

    async def prepare[Deps, Output](
        self,
        definition: AgentDefinition[Deps, Output],
        *,
        model: AgentModelSelector | None = None,
    ) -> PreparedAgentDefinition[Deps, Output]:
        configured_capabilities = await self._build_configured_capabilities()
        sources: tuple[AgentExtensionSource, ...] = (
            *('configuration' for _ in configured_capabilities),
            *('caller' for _ in definition.capabilities),
        )
        caller_capabilities = [
            replace(capability, _summarizer=(await self._router.resolve(capability.summarizer)).handle)
            if isinstance(capability, CompactionCapability) and isinstance(capability.summarizer, ModelRef)
            else capability
            for capability in definition.capabilities
        ]
        unbound_definition = replace(
            definition,
            model=definition.model if model is None else model,
            capabilities=(*configured_capabilities, *caller_capabilities),
        )
        effective_definition = self._route_definition(_bind_definition(unbound_definition))
        resolved = await self._router.resolve(effective_definition.model)
        context = build_agent_context(
            effective_definition,
            resolved=resolved,
            sources=sources,
            app_schemes=self._resource_schemes,
            app_formats=self._content_formats,
        )

        return PreparedAgentDefinition(definition=effective_definition, context=context, _resolved=resolved)

    def extend_prepared[Deps, Output](
        self,
        prepared: PreparedAgentDefinition[Deps, Output],
        capabilities: tuple[BaseCapability[Deps], ...],
    ) -> PreparedAgentDefinition[Deps, Output]:
        if not capabilities:
            return prepared

        extended = replace(prepared.definition, capabilities=(*prepared.definition.capabilities, *capabilities))
        definition = self._route_definition(_bind_definition(extended))
        sources: tuple[AgentExtensionSource, ...] = (
            *(descriptor.source for descriptor in prepared.context.capabilities),
            *('caller' for _ in capabilities),
        )
        context = build_agent_context(
            definition,
            resolved=prepared._resolved,
            sources=sources,
            app_schemes=self._resource_schemes,
            app_formats=self._content_formats,
        )

        return PreparedAgentDefinition(definition=definition, context=context, _resolved=prepared._resolved)

    def mount_read_tool[Deps, Output](
        self,
        prepared: PreparedAgentDefinition[Deps, Output],
        *,
        limits: ResourceLimits = ResourceLimits(),
        fallback_schemes: tuple[SchemeHandler, ...] = (),
    ) -> PreparedAgentDefinition[Deps, Output]:
        """Add the `read` tool when a scheme handler of the app, the definition or a capability can serve it.

        Call it after the last capability. `fallback_schemes` never add the tool alone. Use one to tell the model why
        the agent cannot read local files.
        """
        if not prepared.context.resource_schemes:
            return prepared

        definition = prepared.definition
        definition = replace(definition, resource_schemes=(*definition.resource_schemes, *fallback_schemes))
        return self.extend_prepared(replace(prepared, definition=definition), (ReadCapability[Deps](limits=limits),))

    def build_prepared[Deps, Output](
        self,
        prepared: PreparedAgentDefinition[Deps, Output],
    ) -> OvidAgent[Deps, Output]:
        definition = prepared.definition
        runtime = self._compiler.compile(definition, prepared._resolved)

        return OvidAgent(
            runtime=runtime,
            diagnostics=build_diagnostics(definition, prepared._resolved, prepared.context),
            runtime_resolver=lambda selector: self._build_runtime_for_model(definition, selector),
            redactor=definition.redactor,
            deps_type=definition.deps_type,
        )

    async def build[Deps, Output](
        self,
        definition: AgentDefinition[Deps, Output],
        *,
        model: AgentModelSelector | None = None,
    ) -> OvidAgent[Deps, Output]:
        prepared = await self.prepare(definition, model=model)
        return self.build_prepared(prepared)

    async def _build_runtime_for_model[Deps, Output](
        self,
        definition: AgentDefinition[Deps, Output],
        model: AgentModelSelector,
    ) -> AgentRuntime[Deps, Output]:
        effective_definition = replace(definition, model=model)
        resolved = await self._router.resolve(model)

        return self._compiler.compile(effective_definition, resolved)

    def _route_definition[Deps, Output](
        self, definition: AgentDefinition[Deps, Output]
    ) -> AgentDefinition[Deps, Output]:
        """Build the resource router of one agent, and give it to each `ReadCapability`."""
        router = ResourceRouter(
            schemes=(*self._resource_schemes, *definition.resource_schemes),
            formats=(*self._content_formats, *definition.content_formats),
            capabilities=definition.capabilities,
            prefer=definition.resource_prefer,
        )
        capabilities = tuple(
            replace(capability, _router=router) if isinstance(capability, ReadCapability) else capability
            for capability in definition.capabilities
        )

        return replace(definition, capabilities=capabilities)

    async def _build_configured_capabilities[Deps](self) -> tuple[BaseCapability[Deps], ...]:
        async with self._configured_lock:
            if self._configured is None:
                mcp = (
                    create_mcp_capability(
                        config, resolver=self._credential_resolver, token_store=self._get_mcp_token_store(config)
                    )
                    for config in self._mcp_configs
                )
                specs = (
                    self._capability_types.build(
                        spec, credentials=self._credentials, resolver=self._credential_resolver
                    )
                    for spec in self._capability_specs
                )
                built = await asyncio.gather(*mcp, *specs)
                servers = cast(tuple[MCPServerCapability[Any], ...], tuple(built[: len(self._mcp_configs)]))
                visible = tuple(server for server in servers if server.config.exposure != 'hidden')
                resources = (MCPResourcesCapability[Any](servers=visible),) if visible else ()
                self._configured = (*servers, *resources, *built[len(self._mcp_configs) :])

        return cast(tuple[BaseCapability[Deps], ...], self._configured)

    def _get_mcp_token_store(self, config: MCPServerConfig) -> TokenStore[MCPOAuthRecord] | None:
        transport = config.transport
        if self._mcp_token_stores is None or not isinstance(transport, MCPHTTPTransportConfig):
            return None

        return self._mcp_token_stores(config) if transport.uses_oauth else None


def _bind_definition[Deps, Output](definition: AgentDefinition[Deps, Output]) -> AgentDefinition[Deps, Output]:
    capabilities = tuple(capability.bind(definition.services) for capability in definition.capabilities)
    return replace(definition, capabilities=capabilities)
