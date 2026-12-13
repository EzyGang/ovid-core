from dataclasses import dataclass

import pytest

from ovid_core.capabilities import CapabilityContributions
from ovid_core.plugins import ServiceCapability
from ovid_core.services import (
    AgentServiceBinding,
    AgentServiceCompatibilityError,
    AgentServiceKey,
    AgentServiceRef,
    AgentServiceRequirement,
    AgentServices,
)


@dataclass(frozen=True, slots=True)
class Notebook:
    title: str


NOTEBOOK_KEY = AgentServiceKey(id='test.notebook', api_version=2, value_type=Notebook)


@dataclass(frozen=True, slots=True, kw_only=True)
class NotebookCapability(ServiceCapability[None, Notebook]):
    id: str = 'test.notes'
    notebook: str = 'default'

    def _get_service_ref(self) -> AgentServiceRef[Notebook]:
        return AgentServiceRef(key=NOTEBOOK_KEY, name=self.notebook)

    def _get_required_features(self) -> frozenset[str]:
        return frozenset({'read'})

    def _contribute(self, service: Notebook, /) -> CapabilityContributions[None]:
        return CapabilityContributions(instructions=(f'Use the {service.title} notebook.',))


def _build_services(*features: str) -> AgentServices:
    ref = AgentServiceRef(key=NOTEBOOK_KEY, name='work')
    return AgentServices(
        (AgentServiceBinding(ref=ref, value=Notebook(title='work'), provider='test', features=frozenset(features)),)
    )


def test_service_capability_requires_and_contributes_from_its_bound_service() -> None:
    capability = NotebookCapability(notebook='work')

    bound = capability.bind(_build_services('read', 'write'))

    assert capability.requirements == (
        AgentServiceRequirement(
            service_id='test.notebook', api_version=2, name='work', required_features=frozenset({'read'})
        ),
    )
    assert capability.contributions == CapabilityContributions()
    assert bound.contributions.instructions == ('Use the work notebook.',)
    assert (bound.id, bound.requirements) == (capability.id, capability.requirements)


def test_service_capability_rejects_a_service_without_its_features() -> None:
    with pytest.raises(AgentServiceCompatibilityError, match=r"'test.notes' requires unavailable operations \[read\]"):
        NotebookCapability(notebook='work').bind(_build_services('write'))
