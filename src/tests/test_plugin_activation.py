import sys
from pathlib import Path

import pytest
from pydantic_ai.models.test import TestModel
from pytest_mock import MockerFixture

from ovid_core.agents import AgentDefinition
from ovid_core.capabilities import BaseCapability
from ovid_core.config import OvidConfig, PluginConfig
from ovid_core.errors import ExtensionCollisionError, PluginError
from ovid_core.plugins import (
    PluginActivationContext,
    PluginCatalog,
    PluginCatalogEntry,
    PluginHost,
    PluginRegistrar,
    ScopedPluginRegistrar,
)
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from tests.support.agent_consumer import AgentDependencies
from tests.support.agent_helpers import create_agent_factory
from tests.support.plugin_consumer import (
    AsyncRecordingPlugin,
    DescribedCapabilityFactory,
    RecordingPlugin,
    TrackerConfiguration,
    build_plugin_catalog,
)


def _build_config(*plugin_ids: str, allowlist: tuple[str, ...] | None = None, **plugins: PluginConfig) -> OvidConfig:
    return OvidConfig(plugins={**dict.fromkeys(plugin_ids, PluginConfig()), **plugins}, plugin_allowlist=allowlist)


def _build_definition(*capabilities: BaseCapability[AgentDependencies]) -> AgentDefinition[AgentDependencies, str]:
    return AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'), deps_type=AgentDependencies, output_type=str, capabilities=capabilities
    )


@pytest.fixture
def catalog_module(tmp_path: Path, mocker: MockerFixture) -> PluginCatalog:
    """Return a catalog entry whose module fails when Python imports it."""
    mocker.patch.object(sys, 'path', [str(tmp_path), *sys.path])
    mocker.patch.dict(sys.modules)
    (tmp_path / 'jira_plugin.py').write_text("raise RuntimeError('imported')\n")
    entry = PluginCatalogEntry(
        id='jira',
        distribution='jira-plugin',
        version='1.0.0',
        entry_point='jira_plugin:plugin',
        requires_ovid_core=None,
        compatible=True,
        reason=None,
    )
    return PluginCatalog(entries=(entry,))


async def test_enabled_plugin_contributes_namespaced_extensions_with_its_configuration(mocker: MockerFixture) -> None:
    events: list[str] = []
    catalog = build_plugin_catalog(mocker, RecordingPlugin(id='jira', events=events, config_model=TrackerConfiguration))
    config = _build_config(jira=PluginConfig(config={'project': 'OPS'}))
    configured = repr(TrackerConfiguration(project='OPS'))
    context = PluginActivationContext(services=AgentServices())

    async with PluginHost.activate(config, catalog) as plugins:
        capabilities = plugins.build_capabilities(services=AgentServices())
        services = plugins.registrar.select_service_factories(providers=('jira.store',), configurators=('jira.label',))
        binding = services.providers[0].create(context=context, config={})
        labelled = services.configurators[0].configure(binding, context=context, config={})
        agent = await create_agent_factory({'primary': TestModel(call_tools=['add'])}).build(
            _build_definition(*capabilities)
        )
        deps = AgentDependencies(prefix='jira')
        await agent.run('Add.', deps=deps)

        assert events == ['jira:start']

    assert [(capability.id, capability.description) for capability in capabilities] == [
        ('jira.math', None),
        ('jira.notes', configured),
    ]
    assert (binding.value, labelled.identity) == (TrackerConfiguration(project='OPS'), configured)
    assert plugins.skill_directories == (Path('/skills/jira'),)
    assert deps.events == ['jira:add']
    assert events == ['jira:start', 'jira:stop']


async def test_contributions_select_capabilities_in_registration_order(mocker: MockerFixture) -> None:
    catalog = build_plugin_catalog(mocker, RecordingPlugin(id='jira', events=[]))

    async with PluginHost.activate(_build_config(jira=PluginConfig(contributions=('jira.notes',))), catalog) as plugins:
        assert [capability.id for capability in plugins.build_capabilities(services=AgentServices())] == ['jira.notes']


async def test_host_exposes_service_configurator_ids_in_registration_order(mocker: MockerFixture) -> None:
    catalog = build_plugin_catalog(mocker, RecordingPlugin(id='jira', events=[]))

    async with PluginHost.activate(_build_config('jira'), catalog) as plugins:
        ids = plugins.service_configurator_ids
        services = plugins.registrar.select_service_factories(providers=('jira.store',), configurators=ids)

    assert ids == ('jira.label', 'jira.audit')
    assert [configurator.id for configurator in services.configurators] == list(ids)


async def test_disabled_plugin_is_never_imported(catalog_module: PluginCatalog) -> None:
    async with PluginHost.activate(_build_config(jira=PluginConfig(enabled=False)), catalog_module) as plugins:
        assert plugins.capability_ids == ()

    assert 'jira_plugin' not in sys.modules


@pytest.mark.parametrize(
    ('config', 'plugin_id', 'message'),
    [
        (_build_config('jira', allowlist=('confluence',)), 'jira', "Plugin 'jira' is not in the plugin allowlist"),
        (
            _build_config('jira', 'confluence', allowlist=('jira',)),
            'confluence',
            "'confluence' is not in the plugin allow",
        ),
        (_build_config('jira', 'absent'), 'absent', "Plugin 'absent' is not installed"),
    ],
)
async def test_rejected_plugin_fails_before_any_import(
    catalog_module: PluginCatalog,
    config: OvidConfig,
    plugin_id: str,
    message: str,
) -> None:
    with pytest.raises(PluginError, match=message) as error:
        async with PluginHost.activate(config, catalog_module, strict=True):
            pass

    assert (error.value.plugin_id, error.value.phase) == (plugin_id, 'load')
    assert 'jira_plugin' not in sys.modules


@pytest.mark.parametrize(
    ('model', 'plugin_config', 'message'),
    [
        (TrackerConfiguration, PluginConfig(config={'team': 'ops'}), "Plugin 'jira' configuration is invalid: project"),
        (None, PluginConfig(config={'project': 'OPS'}), "Plugin 'jira' accepts no configuration"),
        (None, PluginConfig(contributions=('jira.missing',)), "Plugin 'jira' has no capability 'jira.missing'"),
    ],
)
async def test_bad_plugin_configuration_names_plugin_and_problem(
    mocker: MockerFixture,
    model: type[TrackerConfiguration] | None,
    plugin_config: PluginConfig,
    message: str,
) -> None:
    events: list[str] = []
    catalog = build_plugin_catalog(mocker, RecordingPlugin(id='jira', events=events, config_model=model))

    with pytest.raises(PluginError, match=message) as error:
        async with PluginHost.activate(_build_config(jira=plugin_config), catalog, strict=True):
            pass

    assert (error.value.plugin_id, error.value.phase) == ('jira', 'config')
    assert events == []


async def test_register_failure_starts_no_plugin(mocker: MockerFixture) -> None:
    events: list[str] = []
    alpha = RecordingPlugin(id='alpha', events=events)
    beta = RecordingPlugin(id='beta', events=events, failure='register')

    with pytest.raises(PluginError, match="Plugin 'beta' failed to register: registration broke") as error:
        async with PluginHost.activate(
            _build_config('alpha', 'beta'), build_plugin_catalog(mocker, alpha, beta), strict=True
        ):
            pass

    assert (error.value.plugin_id, error.value.phase) == ('beta', 'register')
    assert events == []


async def test_startup_failure_shuts_down_started_plugins_in_reverse_order(mocker: MockerFixture) -> None:
    events: list[str] = []
    alpha = RecordingPlugin(id='alpha', events=events)
    beta = AsyncRecordingPlugin(id='beta', events=events)
    gamma = RecordingPlugin(id='gamma', events=events, failure='startup')

    with pytest.raises(PluginError, match="Plugin 'gamma' failed during startup: startup broke") as error:
        async with PluginHost.activate(
            _build_config('alpha', 'beta', 'gamma'), build_plugin_catalog(mocker, alpha, beta, gamma), strict=True
        ):
            pass

    assert (error.value.plugin_id, error.value.phase) == ('gamma', 'startup')
    assert events == ['alpha:start', 'beta:start', 'gamma:start', 'beta:stop', 'alpha:stop']


async def test_failed_plugins_are_off_and_the_other_plugins_start_once(
    mocker: MockerFixture, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[str] = []
    catalog = build_plugin_catalog(
        mocker,
        RecordingPlugin(id='alpha', events=events),
        RecordingPlugin(id='beta', events=events, failure='register'),
        RecordingPlugin(id='gamma', events=events, failure='startup'),
        AsyncRecordingPlugin(id='delta', events=events),
    )
    config = _build_config('absent', 'alpha', 'beta', 'gamma', 'delta')

    async with PluginHost.activate(config, catalog) as plugins:
        failures = {plugin_id: error.phase for plugin_id, error in plugins.failures.items()}
        capability_ids = plugins.capability_ids
        with pytest.raises(PluginError):
            plugins.registrar.select_capability_factories(('gamma.math',))

    assert failures == {'absent': 'load', 'beta': 'register', 'gamma': 'startup'}
    assert capability_ids == ('alpha.math', 'alpha.notes', 'delta.math', 'delta.notes')
    assert events == ['alpha:start', 'gamma:start', 'delta:start', 'delta:stop', 'alpha:stop']
    assert [record.message for record in caplog.records] == [
        "Plugin 'absent' is not installed",
        "Plugin 'beta' failed to register: registration broke",
        "Plugin 'gamma' failed during startup: startup broke",
    ]


async def test_shutdown_runs_in_reverse_order_after_a_shutdown_failure(mocker: MockerFixture) -> None:
    events: list[str] = []
    alpha = RecordingPlugin(id='alpha', events=events, failure='shutdown')
    beta = RecordingPlugin(id='beta', events=events)

    with pytest.raises(PluginError, match="Plugin 'alpha' failed during shutdown: shutdown broke") as error:
        async with PluginHost.activate(_build_config('alpha', 'beta'), build_plugin_catalog(mocker, alpha, beta)):
            pass

    assert (error.value.plugin_id, error.value.phase) == ('alpha', 'shutdown')
    assert events == ['alpha:start', 'beta:start', 'beta:stop', 'alpha:stop']


async def test_shared_tool_wire_name_names_both_plugins(mocker: MockerFixture) -> None:
    catalog = build_plugin_catalog(
        mocker, RecordingPlugin(id='alpha', events=[]), RecordingPlugin(id='beta', events=[])
    )

    async with PluginHost.activate(_build_config('alpha', 'beta'), catalog) as plugins:
        capabilities = plugins.build_capabilities(services=AgentServices())
        agent = await create_agent_factory({'primary': TestModel(call_tools=['add'])}).build(
            _build_definition(*capabilities)
        )

        with pytest.raises(ExtensionCollisionError) as error:
            await agent.run('Add.', deps=AgentDependencies(prefix='clash'))

    assert str(error.value) == (
        "Tool name 'add' comes from capability 'alpha.math' and capability 'beta.math'. "
        'Rename or prefix one of the tools.'
    )


async def test_shared_tool_id_names_both_plugins(mocker: MockerFixture) -> None:
    alpha = RecordingPlugin(id='alpha', events=[], tool_id='add')
    beta = RecordingPlugin(id='beta', events=[], tool_id='add')

    async with PluginHost.activate(
        _build_config('alpha', 'beta'), build_plugin_catalog(mocker, alpha, beta)
    ) as plugins:
        capabilities = plugins.build_capabilities(services=AgentServices())

        with pytest.raises(ExtensionCollisionError) as error:
            await create_agent_factory({'primary': TestModel()}).build(_build_definition(*capabilities))

    assert str(error.value) == "Duplicate tool ID 'add' from capability 'alpha.math' and capability 'beta.math'"


@pytest.mark.parametrize('capability_id', ['confluence.math', 'jira.'])
def test_scoped_registrar_rejects_ids_outside_the_plugin_namespace(capability_id: str) -> None:
    registrar = ScopedPluginRegistrar(plugin_id='jira')

    with pytest.raises(PluginError, match=f"capability ID '{capability_id}' must start with 'jira.'") as error:
        registrar.register_capability(BaseCapability(id=capability_id))

    assert (error.value.plugin_id, error.value.phase) == ('jira', 'register')


def test_capability_factory_must_build_its_registered_id() -> None:
    scope = ScopedPluginRegistrar(plugin_id='jira')
    registrar = PluginRegistrar()
    scope.register_capability(DescribedCapabilityFactory(id='jira.notes', built_id='confluence.notes'))
    scope.commit(registrar)
    factory = registrar.select_capability_factories(('jira.notes',))[0]

    with pytest.raises(PluginError, match="capability factory 'jira.notes' built 'confluence.notes'") as error:
        factory.create(context=PluginActivationContext(services=AgentServices()))

    assert error.value.plugin_id == 'jira'
