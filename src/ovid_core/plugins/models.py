from abc import abstractmethod
from collections.abc import Awaitable
from typing import Literal, Protocol, runtime_checkable

from ovid_core.models import BaseModel
from ovid_core.plugins.activation import ScopedPluginRegistrar


class PluginCatalogEntry(BaseModel):
    id: str
    distribution: str
    version: str
    entry_point: str
    requires_ovid_core: str | None
    compatible: bool
    reason: str | None


class PluginCatalog(BaseModel):
    entries: tuple[PluginCatalogEntry, ...] = ()

    def get(self, plugin_id: str) -> PluginCatalogEntry | None:
        return next((entry for entry in self.entries if entry.id == plugin_id), None)


@runtime_checkable
class OvidPlugin(Protocol):
    @property
    @abstractmethod
    def id(self) -> str: ...

    @property
    @abstractmethod
    def version(self) -> str: ...

    @property
    @abstractmethod
    def api_version(self) -> Literal[1]: ...

    @property
    @abstractmethod
    def config_model(self) -> type[BaseModel] | None: ...

    @abstractmethod
    def register(self, registrar: ScopedPluginRegistrar) -> None | Awaitable[None]: ...
