from dataclasses import dataclass
from pathlib import Path

import pytest

from ovid_core.services import AgentServiceBinding, AgentServiceCompatibilityError, AgentServiceRef, AgentServices
from ovid_core.workspace_root import WORKSPACE_ROOT_SERVICE_KEY


@dataclass(frozen=True, slots=True)
class Session:
    location: Path | None

    @property
    def root(self) -> Path | None:
        return self.location


@pytest.mark.parametrize('root', (Path('/workspace/project'), None))
def test_root_service_gives_the_root_of_a_session(root: Path | None) -> None:
    ref = AgentServiceRef(key=WORKSPACE_ROOT_SERVICE_KEY)
    services = AgentServices((AgentServiceBinding(ref=ref, value=Session(root), provider='app'),))

    assert services.resolve(ref).root == root


def test_root_service_rejects_a_value_without_a_root() -> None:
    ref = AgentServiceRef(key=WORKSPACE_ROOT_SERVICE_KEY)

    with pytest.raises(AgentServiceCompatibilityError, match='incompatible value type'):
        AgentServices((AgentServiceBinding(ref=ref, value=object(), provider='app'),))
