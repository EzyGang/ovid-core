from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Self

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.services import AgentServiceRef, AgentServiceRequirement, AgentServices


@dataclass(frozen=True, slots=True, kw_only=True)
class ServiceCapability[Deps, Service](BaseCapability[Deps], ABC):
    """Contribute from one agent service that `bind` resolves."""

    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)
    requirements: tuple[AgentServiceRequirement, ...] = field(init=False)

    def __post_init__(self) -> None:
        ref = self._get_service_ref()
        object.__setattr__(self, 'contributions', CapabilityContributions())
        object.__setattr__(
            self,
            'requirements',
            (
                AgentServiceRequirement(
                    service_id=ref.key.id,
                    api_version=ref.key.api_version,
                    name=ref.name,
                    required_features=self._get_required_features(),
                ),
            ),
        )

    def bind(self, services: AgentServices) -> Self:
        super().bind(services)
        service = services.resolve(self._get_service_ref())
        bound = replace(self)
        object.__setattr__(bound, 'contributions', self._contribute(service))
        return bound

    @abstractmethod
    def _get_service_ref(self) -> AgentServiceRef[Service]: ...

    @abstractmethod
    def _get_required_features(self) -> frozenset[str]: ...

    @abstractmethod
    def _contribute(self, service: Service, /) -> CapabilityContributions[Deps]: ...
