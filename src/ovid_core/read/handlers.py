from abc import abstractmethod
from typing import Any, Protocol, runtime_checkable

from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSource, ResourceSpec
from ovid_core.tools.base import ToolExecutionContext


RESERVED_SCHEMES = frozenset({'file', 'skill'})


class SchemeHandler(Protocol):
    """Resolve the URLs of one scheme.

    `id` is stable and unique in one agent. `scheme` is the lowercase URL scheme without `://`.
    The `file` scheme handler receives a path. The other handlers receive the full URL.
    """

    @property
    @abstractmethod
    def id(self) -> str: ...

    @property
    @abstractmethod
    def scheme(self) -> str: ...

    @property
    @abstractmethod
    def spec(self) -> ResourceSpec: ...

    @abstractmethod
    async def resolve(self, url: str, request: ResourceRequest, context: ToolExecutionContext[Any]) -> Resource: ...

    @abstractmethod
    def prompt_doc(self) -> str | None:
        """Return one instruction line for the model, or `None` to keep the scheme out of the instructions."""


@runtime_checkable
class FileSchemeHandler(SchemeHandler, Protocol):
    """Resolve a `file`-backed scheme, and give the bytes of a file to a format handler."""

    @abstractmethod
    async def open_source(self, url: str, limits: ResourceLimits, context: ToolExecutionContext[Any]) -> ResourceSource:
        """Return the source of a file without reading the file.

        Give a `ResourceStream` that reads lazily. The router reads only the first bytes to detect the media type.
        """


class FormatHandler(Protocol):
    """Render the bytes of one content format.

    `media_types` are lowercase media types. `extensions` are lowercase file extensions with the leading dot.
    `render` must keep pages, rows, and columns in `limits`, and set `next_offset` after a cut.
    """

    @property
    @abstractmethod
    def id(self) -> str: ...

    @property
    @abstractmethod
    def media_types(self) -> tuple[str, ...]: ...

    @property
    @abstractmethod
    def extensions(self) -> tuple[str, ...]: ...

    @property
    @abstractmethod
    def operations(self) -> tuple[str, ...]: ...

    @abstractmethod
    async def render(
        self,
        source: ResourceSource,
        request: ResourceRequest,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource: ...
