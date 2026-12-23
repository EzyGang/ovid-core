import re

import pytest
from pydantic_ai.models.test import TestModel

from ovid_core import AgentDefinition
from ovid_core.capabilities import BaseCapability
from ovid_core.routing import ModelRef
from ovid_core.services import (
    AgentServiceBinding,
    AgentServiceCollisionError,
    AgentServiceKey,
    AgentServiceMissingError,
    AgentServiceRef,
    AgentServiceRequirement,
    AgentServices,
)
from tests.support.agent_helpers import create_agent_factory


def build_ref(api_version: int) -> AgentServiceRef[str]:
    return AgentServiceRef(key=AgentServiceKey(id='test.workspace', api_version=api_version, value_type=str))


def build_binding(api_version: int, *compatible_versions: int) -> AgentServiceBinding[str]:
    return AgentServiceBinding(
        ref=build_ref(api_version),
        value='workspace',
        provider='test',
        compatible_versions=frozenset(compatible_versions),
    )


def build_definition(binding: AgentServiceBinding[str]) -> AgentDefinition[None, str]:
    requirement = AgentServiceRequirement(service_id='test.workspace', api_version=10)
    return AgentDefinition[None, str](
        model=ModelRef(name='working'),
        deps_type=type(None),
        output_type=str,
        capabilities=(BaseCapability[None](id='older', requirements=(requirement,)),),
        services=AgentServices((binding,)),
    )


def test_binding_answers_for_its_own_and_its_compatible_versions() -> None:
    binding = build_binding(11, 10)
    services = AgentServices((binding,))

    assert services.get_binding(build_ref(11)) is binding
    assert services.get_binding(build_ref(10)) is binding
    assert services.resolve(build_ref(10)) == 'workspace'
    assert services.contains(build_ref(10))
    assert not services.contains(build_ref(9))


@pytest.mark.parametrize('version', (0, 11))
def test_binding_rejects_compatible_versions_outside_the_older_range(version: int) -> None:
    with pytest.raises(ValueError, match='positive and lower'):
        build_binding(11, version)


@pytest.mark.parametrize(
    ('bindings', 'version'),
    (
        ((build_binding(11, 10), build_binding(10)), 10),
        ((build_binding(10), build_binding(11, 10)), 10),
        ((build_binding(12, 9), build_binding(11, 9)), 9),
    ),
)
def test_registry_rejects_two_bindings_for_one_version(
    bindings: tuple[AgentServiceBinding[str], ...], version: int
) -> None:
    with pytest.raises(AgentServiceCollisionError, match=f"'test.workspace' API {version}, name 'default'"):
        AgentServices(bindings)


async def test_agent_reports_the_consumer_of_a_compatible_version() -> None:
    factory = create_agent_factory({'working': TestModel(model_name='working')})

    agent = await factory.build(build_definition(build_binding(11, 10)))

    (service,) = agent.diagnostics.services
    assert (service.api_version, service.consumers) == (11, ('older',))


async def test_agent_construction_names_the_available_versions() -> None:
    factory = create_agent_factory({'working': TestModel(model_name='working')})
    message = "Service 'test.workspace' API 10, name 'default' is not bound; available API versions: [9, 11]"

    with pytest.raises(AgentServiceMissingError, match=re.escape(message)):
        await factory.build(build_definition(build_binding(11, 9)))


def test_missing_service_without_other_versions_names_no_versions() -> None:
    other_name = AgentServiceRef(key=build_ref(11).key, name='other')

    with pytest.raises(AgentServiceMissingError, match="name 'other' is not bound$"):
        AgentServices((build_binding(11),)).resolve(other_name)
