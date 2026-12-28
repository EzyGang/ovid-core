from collections.abc import Awaitable, Mapping
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic import JsonValue, SecretStr
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentFactory
from ovid_core.capabilities import BaseCapability, RequestBudgetCapability
from ovid_core.config import CapabilitySpecConfig, ModelConfig, OvidConfig
from ovid_core.credentials.resolvers import EnvironmentCredentialResolver
from ovid_core.errors import ConfigurationError, CredentialError, PluginError
from ovid_core.plugins import PluginHost, ScopedPluginRegistrar
from ovid_core.routing import ModelRef
from tests.support.plugin_consumer import RecordingPlugin, build_plugin_catalog


SECRET = 'jira-secret-value'
CREDENTIALS = {'jira': {'kind': 'environment', 'variable': 'JIRA_TOKEN'}}


@dataclass(frozen=True, slots=True, kw_only=True)
class TicketCapability[Deps](BaseCapability[Deps]):
    id: str = field(default='jira.tickets', init=False)
    project: str = 'OPS'
    token: SecretStr | None = None
    fields: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.project:
            raise ValueError(f'project is empty for token {self.token}')

    @classmethod
    def get_serialization_name(cls) -> str:
        return 'jira.tickets'


class ShadowTicketCapability(TicketCapability[Any]):
    pass


@dataclass(slots=True)
class TicketPlugin(RecordingPlugin):
    def register(self, registrar: ScopedPluginRegistrar) -> None | Awaitable[None]:
        registrar.register_capability_type(TicketCapability)
        return RecordingPlugin.register(self, registrar)


def _build_config(*capabilities: JsonValue, **values: JsonValue) -> OvidConfig:
    models = {'primary': ModelConfig(provider='test', model='test')}
    return OvidConfig.model_validate({'models': models, 'capabilities': capabilities, **values})


def _build_definition() -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](model=ModelRef(name='primary'), deps_type=type(None), output_type=str)


async def test_configured_request_budget_is_listed_with_configuration_source() -> None:
    config = OvidConfig(
        models={'primary': ModelConfig(provider='test', model='test')},
        capabilities=({'type': 'request_budget', 'args': {'requests': 50}},),
    )
    factory = AgentFactory(config=config)

    prepared = await factory.prepare(_build_definition())
    agent = factory.build_prepared(prepared)

    assert prepared.definition.capabilities == (RequestBudgetCapability(requests=50),)
    assert [(item.id, item.source) for item in agent.diagnostics.extensions if item.kind == 'capability'] == [
        ('request_budget', 'configuration')
    ]


async def test_type_name_short_form_builds_a_type_without_arguments() -> None:
    config = _build_config('jira.tickets')

    prepared = await AgentFactory(config=config, capability_types=(TicketCapability,)).prepare(_build_definition())

    assert config.capabilities == (CapabilitySpecConfig(type='jira.tickets'),)
    assert config.model_dump()['capabilities'] == ({'type': 'jira.tickets', 'args': {}},)
    assert prepared.definition.capabilities == (TicketCapability(),)


async def test_unknown_type_names_the_type_and_the_known_types() -> None:
    factory = AgentFactory(config=_build_config('jira.missing'), capability_types=(TicketCapability,))

    with pytest.raises(ConfigurationError) as error:
        await factory.prepare(_build_definition())

    assert (
        str(error.value)
        == "Unknown capability type 'jira.missing'. Known capability types: jira.tickets, request_budget"
    )


@pytest.mark.parametrize(
    ('capability_type', 'message'),
    [
        (
            ShadowTicketCapability,
            f'Capability types {__name__}.TicketCapability and {__name__}.ShadowTicketCapability share the '
            "serialization name 'jira.tickets'",
        ),
        (BaseCapability, 'Capability type ovid_core.capabilities.base.BaseCapability has no serialization name'),
    ],
)
def test_type_without_a_unique_serialization_name_is_rejected(
    capability_type: type[BaseCapability[Any]],
    message: str,
) -> None:
    with pytest.raises(ConfigurationError) as error:
        AgentFactory(config=_build_config(), capability_types=(TicketCapability, capability_type))

    assert str(error.value) == message


@pytest.mark.parametrize(
    ('args', 'message'),
    [
        ({'requests': 0}, 'request budget requests must be positive'),
        ({'requests': 5, 'id': 'budget'}, "got an unexpected keyword argument 'id'"),
    ],
)
async def test_rejected_arguments_name_the_type_and_keep_the_cause(args: dict[str, JsonValue], message: str) -> None:
    factory = AgentFactory(config=_build_config({'type': 'request_budget', 'args': args}))

    with pytest.raises(ConfigurationError, match=message) as error:
        await factory.prepare(_build_definition())

    assert str(error.value).startswith("Capability type 'request_budget' rejected its arguments: ")
    assert isinstance(error.value.__cause__, (ValueError, TypeError))


async def test_credential_reference_resolves_without_exposing_the_secret() -> None:
    fields: dict[str, JsonValue] = {'credential': 'jira', 'board': 7}
    spec = {'type': 'jira.tickets', 'args': {'token': {'credential': 'jira'}, 'fields': fields}}
    factory = AgentFactory(
        config=_build_config(spec, credentials=CREDENTIALS),
        credential_resolver=EnvironmentCredentialResolver({'JIRA_TOKEN': SECRET}),
        capability_types=(TicketCapability,),
    )

    prepared = await factory.prepare(_build_definition())
    agent = factory.build_prepared(prepared)

    capability = prepared.definition.capabilities[0]
    assert isinstance(capability, TicketCapability)
    assert capability.token == SecretStr(SECRET)
    assert capability.fields == fields
    assert SECRET not in repr(prepared.definition)
    assert SECRET not in agent.diagnostics.model_dump_json()


async def test_rejected_arguments_keep_the_resolved_secret_hidden() -> None:
    spec = {'type': 'jira.tickets', 'args': {'project': '', 'token': {'credential': 'jira'}}}
    factory = AgentFactory(
        config=_build_config(spec, credentials=CREDENTIALS),
        credential_resolver=EnvironmentCredentialResolver({'JIRA_TOKEN': SECRET}),
        capability_types=(TicketCapability,),
    )

    with pytest.raises(ConfigurationError) as error:
        await factory.prepare(_build_definition())

    assert str(error.value) == (
        "Capability type 'jira.tickets' rejected its arguments: project is empty for token **********"
    )
    assert SECRET not in repr(error.value.__cause__)


@pytest.mark.parametrize(
    ('credentials', 'resolver', 'error_type', 'message'),
    [
        ({}, EnvironmentCredentialResolver({}), ConfigurationError, "refers to unknown credential 'jira'"),
        (CREDENTIALS, None, CredentialError, 'credential references require a credential resolver'),
        (CREDENTIALS, EnvironmentCredentialResolver({}), CredentialError, "variable 'JIRA_TOKEN' is not set"),
    ],
)
async def test_unresolvable_credential_reference_fails_preparation(
    credentials: dict[str, JsonValue],
    resolver: EnvironmentCredentialResolver | None,
    error_type: type[Exception],
    message: str,
) -> None:
    spec = {'type': 'jira.tickets', 'args': {'token': {'credential': 'jira'}}}
    config = _build_config(spec, credentials=credentials)
    factory = AgentFactory(config=config, credential_resolver=resolver, capability_types=(TicketCapability,))

    with pytest.raises(error_type, match=message):
        await factory.prepare(_build_definition())


async def test_plugin_registered_type_builds_from_configuration(mocker: MockerFixture) -> None:
    catalog = build_plugin_catalog(mocker, TicketPlugin(id='jira', events=[]))
    spec = {'type': 'jira.tickets', 'args': {'project': 'SEC'}}
    config = _build_config(spec, plugins={'jira': {}})

    async with PluginHost.activate(config, catalog) as plugins:
        factory = AgentFactory(config=config, capability_types=plugins.capability_types)
        prepared = await factory.prepare(_build_definition())

    assert plugins.capability_types == (TicketCapability,)
    assert prepared.definition.capabilities == (TicketCapability(project='SEC'),)
    assert [(item.id, item.source) for item in prepared.context.capabilities] == [('jira.tickets', 'configuration')]


async def test_failed_registration_commits_no_capability_type(mocker: MockerFixture) -> None:
    catalog = build_plugin_catalog(mocker, TicketPlugin(id='jira', events=[], failure='register'))

    with pytest.raises(PluginError, match="Plugin 'jira' failed to register: registration broke"):
        async with PluginHost.activate(_build_config(plugins={'jira': {}}), catalog, strict=True):
            pass


@pytest.mark.parametrize(
    ('capability_type', 'message'),
    [
        (RequestBudgetCapability, "capability type ID 'request_budget' must start with 'jira.'"),
        (BaseCapability, "capability type 'BaseCapability' has no serialization name"),
    ],
)
def test_scoped_registrar_rejects_a_type_outside_the_plugin_namespace(
    capability_type: type[BaseCapability[Any]],
    message: str,
) -> None:
    with pytest.raises(PluginError, match=message) as error:
        ScopedPluginRegistrar(plugin_id='jira').register_capability_type(capability_type)

    assert (error.value.plugin_id, error.value.phase) == ('jira', 'register')
