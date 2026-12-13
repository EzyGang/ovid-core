import sys
from collections.abc import Awaitable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import JsonValue
from pytest_mock import MockerFixture

from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.models import BaseModel
from ovid_core.plugins import PluginActivationContext, PluginCatalog, PluginCatalogEntry, ScopedPluginRegistrar
from ovid_core.services import AgentServiceBinding, AgentServiceKey, AgentServiceRef, AgentServiceRequirement
from ovid_core.tools import ToolPresentation
from tests.support.agent_consumer import AddTool, AgentDependencies


class TrackerConfiguration(BaseModel):
    project: str


@dataclass(frozen=True, slots=True)
class DescribedCapabilityFactory:
    id: str
    built_id: str
    requirements: tuple[AgentServiceRequirement, ...] = ()

    def create(self, *, context: PluginActivationContext) -> BaseCapability[Any]:
        return BaseCapability(id=self.built_id, description=repr(context.configuration))


@dataclass(slots=True)
class RecordingPlugin:
    """Register one capability of each kind, one service factory of each kind, and record its lifecycle."""

    id: str
    events: list[str]
    config_model: type[BaseModel] | None = None
    failure: Literal['register', 'startup', 'shutdown'] | None = None
    version: str = '1.0.0'
    api_version: Literal[1] = 1
    tool_id: str | None = None

    def register(self, registrar: ScopedPluginRegistrar) -> None | Awaitable[None]:
        tool = AddTool()
        tool.id = self.tool_id or f'{self.id}.math.add'
        tool.presentation = ToolPresentation(wire_name='add')
        contributions = CapabilityContributions[AgentDependencies](tools=(tool,))
        registrar.register_capability(
            BaseCapability[AgentDependencies](id=f'{self.id}.math', contributions=contributions)
        )
        registrar.register_capability(DescribedCapabilityFactory(id=f'{self.id}.notes', built_id=f'{self.id}.notes'))
        registrar.register_service_provider(id=f'{self.id}.store', factory=self._store)
        registrar.register_service_configurator(
            id=f'{self.id}.label', provider_id=f'{self.id}.store', factory=self._format_label
        )
        registrar.register_service_configurator(
            id=f'{self.id}.audit', provider_id=f'{self.id}.store', factory=self._format_label
        )
        registrar.register_skills(Path('/skills') / self.id)
        registrar.register_startup_callback(self._start)
        registrar.register_shutdown_callback(self._stop)
        if self.failure == 'register':
            raise RuntimeError('registration broke')

    async def _start(self) -> None:
        self.events.append(f'{self.id}:start')
        if self.failure == 'startup':
            raise RuntimeError('startup broke')

    async def _stop(self) -> None:
        self.events.append(f'{self.id}:stop')
        if self.failure == 'shutdown':
            raise RuntimeError('shutdown broke')

    def _store(self, *, context: PluginActivationContext, config: dict[str, JsonValue]) -> AgentServiceBinding[Any]:
        del config
        key = AgentServiceKey[Any](id=f'{self.id}.store', api_version=1)
        return AgentServiceBinding(
            ref=AgentServiceRef(key=key), value=context.configuration, provider=f'{self.id}.store'
        )

    def _format_label(
        self,
        binding: AgentServiceBinding[Any],
        *,
        context: PluginActivationContext,
        config: dict[str, JsonValue],
    ) -> AgentServiceBinding[Any]:
        del config
        return AgentServiceBinding(
            ref=binding.ref, value=binding.value, provider=binding.provider, identity=repr(context.configuration)
        )


@dataclass(slots=True)
class AsyncRecordingPlugin(RecordingPlugin):
    async def register(self, registrar: ScopedPluginRegistrar) -> None:
        RecordingPlugin.register(self, registrar)


def build_plugin_catalog(mocker: MockerFixture, *plugins: RecordingPlugin) -> PluginCatalog:
    entries: list[PluginCatalogEntry] = []

    for plugin in plugins:
        attribute = plugin.id.replace('.', '_')
        mocker.patch.object(sys.modules[__name__], attribute, plugin, create=True)
        entries.append(
            PluginCatalogEntry(
                id=plugin.id,
                distribution=f'{attribute}-plugin',
                version=plugin.version,
                entry_point=f'{__name__}:{attribute}',
                requires_ovid_core=None,
                compatible=True,
                reason=None,
            )
        )

    return PluginCatalog(entries=tuple(entries))
