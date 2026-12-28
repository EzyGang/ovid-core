import logging
from collections.abc import AsyncGenerator, Generator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from inspect import isawaitable
from pathlib import Path
from typing import Any, Self

from pydantic import JsonValue, ValidationError

from ovid_core.capabilities.base import BaseCapability
from ovid_core.config.models import OvidConfig, PluginConfig
from ovid_core.errors import PluginError
from ovid_core.models import BaseModel
from ovid_core.plugins.activation import PluginActivation, ScopedPluginRegistrar
from ovid_core.plugins.discovery import load_plugin
from ovid_core.plugins.models import OvidPlugin, PluginCatalog, PluginCatalogEntry
from ovid_core.plugins.registrar import CapabilityFactory, PluginActivationContext, PluginRegistrar
from ovid_core.read.handlers import FormatHandler, SchemeHandler
from ovid_core.services import AgentServices
from ovid_core.sessions.hooks import BaseSessionHook


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginHost:
    registrar: PluginRegistrar
    capability_plugins: dict[str, str]
    service_configurator_ids: tuple[str, ...]
    capability_types: tuple[type[BaseCapability[Any]], ...]
    skill_directories: tuple[Path, ...]
    session_hooks: tuple[BaseSessionHook, ...]
    resource_schemes: tuple[SchemeHandler, ...]
    content_formats: tuple[FormatHandler, ...]
    failures: dict[str, PluginError]

    @classmethod
    @asynccontextmanager
    async def activate(
        cls, config: OvidConfig, catalog: PluginCatalog, *, strict: bool = False
    ) -> AsyncGenerator[Self]:
        """Start the enabled plugins. A plugin that cannot start goes to `failures`, and the other plugins start once.

        With `strict`, the first failure stops the started plugins and raises its `PluginError`.
        """
        failures = _Failures(strict=strict)
        async with AsyncExitStack() as stack:
            registrar, active = await _start_plugins(config, catalog, failures=failures, stack=stack)
            yield cls(
                registrar=registrar,
                capability_plugins={
                    identifier: item.plugin_id for item in active for identifier in item.capability_ids
                },
                service_configurator_ids=tuple(
                    identifier for item in active for identifier in item.service_configurator_ids
                ),
                capability_types=tuple(entry for item in active for entry in item.capability_types),
                skill_directories=tuple(path for item in active for path in item.skill_directories),
                session_hooks=tuple(hook for item in active for hook in item.session_hooks),
                resource_schemes=tuple(handler for item in active for handler in item.resource_schemes),
                content_formats=tuple(handler for item in active for handler in item.content_formats),
                failures=failures.errors,
            )

    @property
    def capability_ids(self) -> tuple[str, ...]:
        return tuple(self.capability_plugins)

    def build_capabilities(self, *, services: AgentServices) -> tuple[BaseCapability[Any], ...]:
        context = PluginActivationContext(services=services)
        factories = self.registrar.select_capability_factories(self.capability_ids)
        return tuple(self._build_capability(factory, context=context) for factory in factories)

    def _build_capability(self, factory: CapabilityFactory, *, context: PluginActivationContext) -> BaseCapability[Any]:
        plugin_id = self.capability_plugins[factory.id]

        try:
            capability = factory.create(context=context)
            capability.validate_requirements(context.services)
        except Exception as error:
            message = f'Plugin {plugin_id!r} cannot build its capabilities: {error}'
            raise PluginError(message, plugin_id=plugin_id, phase='build') from error

        return capability


@dataclass(frozen=True, slots=True)
class _Failures:
    strict: bool
    errors: dict[str, PluginError] = field(default_factory=dict)

    @contextmanager
    def collect(self, plugin_id: str) -> Generator[None]:
        try:
            yield
        except PluginError as error:
            if self.strict:
                raise
            logger.error(str(error))
            self.errors[plugin_id] = error


async def _start_plugins(
    config: OvidConfig, catalog: PluginCatalog, *, failures: _Failures, stack: AsyncExitStack
) -> tuple[PluginRegistrar, tuple[PluginActivation, ...]]:
    selected: list[tuple[PluginCatalogEntry, PluginConfig]] = []
    for plugin_id, plugin_config in config.plugins.items():
        if plugin_config.enabled:
            with failures.collect(plugin_id):
                selected.append((_get_allowed_entry(plugin_id, config, catalog), plugin_config))

    checked = PluginRegistrar()
    registered: list[tuple[ScopedPluginRegistrar, PluginActivation]] = []
    for entry, plugin_config in selected:
        with failures.collect(entry.id):
            registered.append(await _register(entry, plugin_config, checked))

    # The checked registrar can also hold factories of a plugin that failed later.
    registrar = PluginRegistrar()
    active: list[PluginActivation] = []
    for scope, activation in registered:
        with failures.collect(activation.plugin_id):
            await activation.start(stack)
            scope.commit(registrar)
            active.append(activation)

    return registrar, tuple(active)


def _get_allowed_entry(plugin_id: str, config: OvidConfig, catalog: PluginCatalog) -> PluginCatalogEntry:
    if config.plugin_allowlist is not None and plugin_id not in config.plugin_allowlist:
        raise PluginError(f'Plugin {plugin_id!r} is not in the plugin allowlist', plugin_id=plugin_id, phase='load')

    entry = catalog.get(plugin_id)
    if entry is None:
        raise PluginError(f'Plugin {plugin_id!r} is not installed', plugin_id=plugin_id, phase='load')

    return entry


async def _register(
    entry: PluginCatalogEntry,
    plugin_config: PluginConfig,
    registrar: PluginRegistrar,
) -> tuple[ScopedPluginRegistrar, PluginActivation]:
    plugin = load_plugin(entry)
    scope = ScopedPluginRegistrar(plugin_id=entry.id, configuration=_parse_configuration(plugin, plugin_config.config))

    try:
        registered = plugin.register(scope)
        if isawaitable(registered):
            await registered
        activation = scope.commit(registrar)
    except Exception as error:
        message = f'Plugin {entry.id!r} failed to register: {error}'
        raise PluginError(message, plugin_id=entry.id, phase='register') from error

    contributions = plugin_config.contributions
    if contributions is None:
        return scope, activation

    unknown = sorted(set(contributions) - set(activation.capability_ids))
    if unknown:
        message = f'Plugin {entry.id!r} has no capability {unknown[0]!r}'
        raise PluginError(message, plugin_id=entry.id, phase='config')

    selected = tuple(identifier for identifier in activation.capability_ids if identifier in contributions)
    return scope, replace(activation, capability_ids=selected)


def _parse_configuration(plugin: OvidPlugin, config: dict[str, JsonValue]) -> BaseModel | None:
    if plugin.config_model is None:
        if config:
            raise PluginError(f'Plugin {plugin.id!r} accepts no configuration', plugin_id=plugin.id, phase='config')
        return None

    try:
        return plugin.config_model.model_validate(config)
    except ValidationError as error:
        problems = ', '.join(
            f'{".".join(str(part) for part in problem["loc"]) or "configuration"}: {problem["msg"]}'
            for problem in error.errors(include_url=False, include_input=False)
        )
        message = f'Plugin {plugin.id!r} configuration is invalid: {problems}'
        raise PluginError(message, plugin_id=plugin.id, phase='config') from error
