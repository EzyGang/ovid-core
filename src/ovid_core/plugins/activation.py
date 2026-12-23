from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Literal

from pydantic import JsonValue

from ovid_core.capabilities.base import BaseCapability
from ovid_core.errors import PluginError
from ovid_core.models import BaseModel
from ovid_core.plugins.registrar import (
    CapabilityFactory,
    PluginActivationContext,
    PluginRegistrar,
    ServiceConfiguratorBuilder,
    ServiceProviderBuilder,
)
from ovid_core.read.handlers import RESERVED_SCHEMES, FormatHandler, SchemeHandler
from ovid_core.services import AgentServiceBinding
from ovid_core.sessions.hooks import BaseSessionHook


type PluginCallback = Callable[[], Awaitable[None]]


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginActivation:
    plugin_id: str
    capability_ids: tuple[str, ...]
    service_configurator_ids: tuple[str, ...]
    capability_types: tuple[type[BaseCapability[Any]], ...]
    skill_directories: tuple[Path, ...]
    session_hooks: tuple[BaseSessionHook, ...]
    resource_schemes: tuple[SchemeHandler, ...]
    content_formats: tuple[FormatHandler, ...]
    startup: tuple[PluginCallback, ...]
    shutdown: tuple[PluginCallback, ...]

    async def start(self, stack: AsyncExitStack) -> None:
        for callback in self.startup:
            await self._run(callback, phase='startup')

        for callback in self.shutdown:
            stack.push_async_callback(self._run, callback, phase='shutdown')

    async def _run(self, callback: PluginCallback, *, phase: Literal['startup', 'shutdown']) -> None:
        try:
            await callback()
        except Exception as error:
            message = f'Plugin {self.plugin_id!r} failed during {phase}: {error}'
            raise PluginError(message, plugin_id=self.plugin_id, phase=phase) from error


class ScopedPluginRegistrar:
    """Buffer the registrations of one plugin until the host commits them."""

    def __init__(self, *, plugin_id: str, configuration: BaseModel | None = None) -> None:
        self._plugin_id = plugin_id
        self._configuration = configuration
        self._staged = PluginRegistrar()
        self._pending: list[Callable[[PluginRegistrar], None]] = []
        self._capability_ids: list[str] = []
        self._service_configurator_ids: list[str] = []
        self._capability_types: list[type[BaseCapability[Any]]] = []
        self._skill_directories: list[Path] = []
        self._session_hooks: list[BaseSessionHook] = []
        self._resource_schemes: list[SchemeHandler] = []
        self._content_formats: list[FormatHandler] = []
        self._startup: list[PluginCallback] = []
        self._shutdown: list[PluginCallback] = []

    def register_capability(self, capability: BaseCapability[Any] | CapabilityFactory) -> None:
        identifier = self._require_namespace(capability.id, kind='capability')
        requirements = capability.requirements
        builder = partial(self._build, capability)
        self._stage(
            lambda registrar: registrar.register_capability_factory(
                id=identifier, requirements=requirements, factory=builder
            )
        )
        self._capability_ids.append(identifier)

    def register_capability_type(self, capability_type: type[BaseCapability[Any]]) -> None:
        name = capability_type.get_serialization_name()
        if name is None:
            message = (
                f'Plugin {self._plugin_id!r} capability type {capability_type.__qualname__!r} has no serialization name'
            )
            raise PluginError(message, plugin_id=self._plugin_id, phase='register')

        self._require_namespace(name, kind='capability type')
        self._capability_types.append(capability_type)

    def register_skills(self, path: Path) -> None:
        self._skill_directories.append(path)

    def register_resource_scheme(self, handler: SchemeHandler) -> None:
        self._require_namespace(handler.id, kind='resource scheme')
        if handler.scheme in RESERVED_SCHEMES:
            message = f'Plugin {self._plugin_id!r} cannot register the reserved scheme {handler.scheme!r}'
            raise PluginError(message, plugin_id=self._plugin_id, phase='register')

        self._resource_schemes.append(handler)

    def register_content_format(self, handler: FormatHandler) -> None:
        self._require_namespace(handler.id, kind='content format')
        self._content_formats.append(handler)

    def register_service_provider(self, *, id: str, factory: ServiceProviderBuilder) -> None:
        identifier = self._require_namespace(id, kind='service provider')
        self._stage(
            lambda registrar: registrar.register_service_provider_factory(
                id=identifier, factory=partial(self._build_service, factory)
            )
        )

    def register_service_configurator(self, *, id: str, provider_id: str, factory: ServiceConfiguratorBuilder) -> None:
        identifier = self._require_namespace(id, kind='service configurator')
        self._stage(
            lambda registrar: registrar.register_service_configurator_factory(
                id=identifier, provider_id=provider_id, factory=partial(self._build_service, factory)
            )
        )
        self._service_configurator_ids.append(identifier)

    def register_session_hooks(self, *hooks: BaseSessionHook) -> None:
        self._session_hooks.extend(hooks)

    def register_startup_callback(self, callback: PluginCallback) -> None:
        self._startup.append(callback)

    def register_shutdown_callback(self, callback: PluginCallback) -> None:
        self._shutdown.append(callback)

    def commit(self, registrar: PluginRegistrar) -> PluginActivation:
        for register in self._pending:
            register(registrar)

        return PluginActivation(
            plugin_id=self._plugin_id,
            capability_ids=tuple(self._capability_ids),
            service_configurator_ids=tuple(self._service_configurator_ids),
            capability_types=tuple(self._capability_types),
            skill_directories=tuple(self._skill_directories),
            session_hooks=tuple(self._session_hooks),
            resource_schemes=tuple(self._resource_schemes),
            content_formats=tuple(self._content_formats),
            startup=tuple(self._startup),
            shutdown=tuple(self._shutdown),
        )

    def _stage(self, register: Callable[[PluginRegistrar], None]) -> None:
        register(self._staged)
        self._pending.append(register)

    def _require_namespace(self, identifier: str, *, kind: str) -> str:
        prefix = f'{self._plugin_id}.'
        if identifier.startswith(prefix) and identifier != prefix:
            return identifier

        message = f'Plugin {self._plugin_id!r} {kind} ID {identifier!r} must start with {prefix!r}'
        raise PluginError(message, plugin_id=self._plugin_id, phase='register')

    def _scope_context(self, context: PluginActivationContext) -> PluginActivationContext:
        return replace(context, configuration=self._configuration)

    def _build_service(
        self,
        factory: ServiceProviderBuilder | ServiceConfiguratorBuilder,
        *bindings: AgentServiceBinding[Any],
        context: PluginActivationContext,
        config: dict[str, JsonValue],
    ) -> AgentServiceBinding[Any]:
        try:
            return factory(*bindings, context=self._scope_context(context), config=config)
        except Exception as error:
            if isinstance(error, PluginError) and error.plugin_id is not None:
                raise
            message = f'Plugin {self._plugin_id!r} cannot build its services: {error}'
            raise PluginError(message, plugin_id=self._plugin_id, phase='build') from error

    def _build(
        self,
        capability: BaseCapability[Any] | CapabilityFactory,
        *,
        context: PluginActivationContext,
    ) -> BaseCapability[Any]:
        if isinstance(capability, BaseCapability):
            return capability

        built = capability.create(context=self._scope_context(context))
        if built.id != capability.id:
            message = f'Plugin {self._plugin_id!r} capability factory {capability.id!r} built {built.id!r}'
            raise PluginError(message, plugin_id=self._plugin_id)

        return built
