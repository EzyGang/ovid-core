from dataclasses import dataclass, field

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.read.models import ResourceLimits
from ovid_core.read.router import ResourceRouter
from ovid_core.read.tool import ReadTool


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadCapability[Deps](BaseCapability[Deps]):
    """Contribute the `read` tool and one instruction that lists the active schemes and content formats.

    `AgentFactory.prepare` builds the router from the handlers of the app and of the capabilities.
    """

    id: str = field(default='read', init=False)
    description: str = field(default='Read local paths and resource URLs', init=False)
    defer_loading: bool = field(default=False, init=False)
    limits: ResourceLimits = ResourceLimits()
    _router: ResourceRouter = field(default_factory=ResourceRouter, repr=False)
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[Deps](
            instructions=(self._router.build_instructions,),
            tools=(ReadTool[Deps](self._router, self.limits),),
        )
        object.__setattr__(self, 'contributions', contributions)
