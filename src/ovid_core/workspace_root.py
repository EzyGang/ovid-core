from abc import abstractmethod
from pathlib import Path
from typing import Protocol, runtime_checkable

from ovid_core.services import AgentServiceKey


@runtime_checkable
class WorkspaceRoot(Protocol):
    @property
    @abstractmethod
    def root(self) -> Path | None:
        """The root folder, or `None` for a workspace without a root folder."""


WORKSPACE_ROOT_SERVICE_KEY = AgentServiceKey(
    id='ovid_core.workspace_root',
    api_version=1,
    value_type=WorkspaceRoot,
)
