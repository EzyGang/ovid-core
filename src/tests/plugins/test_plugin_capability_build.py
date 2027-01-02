from dataclasses import dataclass
from typing import Any

import pytest
from pytest_mock import MockerFixture

from ovid_core.capabilities import BaseCapability
from ovid_core.config import OvidConfig, PluginConfig
from ovid_core.errors import PluginError
from ovid_core.plugins import (
    CapabilityFactory,
    PluginActivationContext,
    PluginHost,
    PluginRegistrar,
    ScopedPluginRegistrar,
)
from ovid_core.services import (
    AgentServiceBinding,
    AgentServiceCompatibilityError,
    AgentServiceKey,
    AgentServiceMissingError,
    AgentServiceRef,
    AgentServiceRequirement,
    AgentServices,
)
from tests.support.plugin_consumer import RecordingPlugin, build_plugin_catalog


SERVICES = AgentServices(
    (
        AgentServiceBinding(
            ref=AgentServiceRef(key=AgentServiceKey[str](id='acme.store', api_version=1)),
            value='store',
            provider='test',
            features=frozenset({'read'}),
        ),
    )
)


@dataclass(slots=True)
class CapabilityPlugin(RecordingPlugin):
    capability: BaseCapability[Any] | CapabilityFactory | None = None

    def register(self, registrar: ScopedPluginRegistrar) -> None:
        assert self.capability is not None
        registrar.register_capability(self.capability)


@dataclass(frozen=True, slots=True)
class BrokenFactory:
    id: str
    requirements: tuple[AgentServiceRequirement, ...] = ()

    def create(self, *, context: PluginActivationContext) -> BaseCapability[Any]:
        raise RuntimeError('factory broke')


def build_capability(*, api_version: int = 1, feature: str = 'read') -> BaseCapability[Any]:
    requirement = AgentServiceRequirement(
        service_id='acme.store', api_version=api_version, required_features=frozenset({feature})
    )
    return BaseCapability(id='acme.tools.search', requirements=(requirement,))


@pytest.mark.parametrize(
    ('capability', 'cause', 'details'),
    [
        (build_capability(api_version=99), AgentServiceMissingError, ("'acme.store'", '99')),
        (build_capability(feature='write'), AgentServiceCompatibilityError, ("'acme.store'", 'write')),
        (BrokenFactory(id='acme.tools.search'), RuntimeError, ('factory broke',)),
    ],
)
async def test_failed_capability_build_names_the_plugin_that_registered_the_capability(
    mocker: MockerFixture,
    capability: BaseCapability[Any] | CapabilityFactory,
    cause: type[Exception],
    details: tuple[str, ...],
) -> None:
    catalog = build_plugin_catalog(
        mocker,
        CapabilityPlugin(id='acme', events=[], capability=BaseCapability(id='acme.notes')),
        CapabilityPlugin(id='acme.tools', events=[], capability=capability),
    )
    config = OvidConfig(plugins={'acme': PluginConfig(), 'acme.tools': PluginConfig()})

    async with PluginHost.activate(config, catalog) as plugins:
        with pytest.raises(PluginError) as error:
            plugins.build_capabilities(services=SERVICES)

    message = str(error.value)
    assert (error.value.plugin_id, error.value.phase) == ('acme.tools', 'build')
    assert isinstance(error.value.__cause__, cause)
    assert message.startswith("Plugin 'acme.tools' ")
    assert str(error.value.__cause__) in message
    assert all(detail in message for detail in details)


@pytest.mark.parametrize('cause', [RuntimeError('configurator broke'), PluginError('configurator broke')])
def test_failed_service_configurator_names_its_plugin(mocker: MockerFixture, cause: Exception) -> None:
    with pytest.raises(PluginError) as error:
        run_failing_configurator(mocker, cause)

    assert (error.value.plugin_id, error.value.phase) == ('acme.tools', 'build')
    assert error.value.__cause__ is cause
    assert str(error.value) == "Plugin 'acme.tools' cannot build its services: configurator broke"


def test_service_configurator_error_with_a_plugin_id_stays_unchanged(mocker: MockerFixture) -> None:
    cause = PluginError('store broke', plugin_id='acme', phase='startup')

    with pytest.raises(PluginError) as error:
        run_failing_configurator(mocker, cause)

    assert error.value is cause


def run_failing_configurator(mocker: MockerFixture, cause: Exception) -> None:
    scope = ScopedPluginRegistrar(plugin_id='acme.tools')
    scope.register_service_provider(id='acme.tools.store', factory=mocker.Mock())
    scope.register_service_configurator(
        id='acme.tools.label', provider_id='acme.tools.store', factory=mocker.Mock(side_effect=cause)
    )
    registrar = PluginRegistrar()
    scope.commit(registrar)
    services = registrar.select_service_factories(providers=('acme.tools.store',), configurators=('acme.tools.label',))

    services.configurators[0].configure(
        SERVICES.bindings[0], context=PluginActivationContext(services=SERVICES), config={}
    )
