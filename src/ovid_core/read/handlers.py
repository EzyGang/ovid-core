from abc import abstractmethod
from typing import Any, Protocol, runtime_checkable

from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSource, ResourceSpec
from ovid_core.tools.access import CallAccess
from ovid_core.tools.base import ToolExecutionContext


RESERVED_SCHEMES = frozenset({'file', 'skill', 'http', 'https'})


class SchemeHandler(Protocol):
    """Resolve the URLs of one scheme.

    `id` is stable and unique in one agent. `scheme` is the lowercase URL scheme without `://`.
    The `file` scheme handler receives a path. The other handlers receive the full URL.
    `resolve` receives the read limits. A resource with an `offset` should keep its text within `limits.output_chars`.
    The router cuts a longer framed text as a safety net. It never cuts an unframed text.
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
    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource: ...

    @abstractmethod
    def get_prompt_doc(self) -> str | None:
        """Return one instruction line for the model, or `None` to keep the scheme out of the instructions."""


@runtime_checkable
class FileSchemeHandler(SchemeHandler, Protocol):
    """Resolve a `file`-backed scheme, and give the bytes of a file to a format handler."""

    @abstractmethod
    async def open_source(self, url: str, limits: ResourceLimits, context: ToolExecutionContext[Any]) -> ResourceSource:
        """Return the source of a file without reading the file.

        Give a `ResourceStream` that reads lazily. The router reads only the first bytes to detect the media type.
        """


@runtime_checkable
class AccessDescriber(Protocol):
    """A scheme handler that names what each read reaches, for a permission policy.

    A `file`-backed handler without this method makes each of its reads unknown. A handler with another backing needs
    it only when a read reaches more than its URL.
    """

    @abstractmethod
    def describe_access(self, url: str) -> CallAccess: ...


class FormatHandler(Protocol):
    """Detect and render the bytes of one content format.

    `media_types` are lowercase media types. `extensions` are lowercase file extensions with the leading dot.
    `render` must keep pages, rows, and columns in `limits`, and set `next_offset` after a cut.
    It should keep its text within `output_chars`. The router cuts a longer text as a safety net.

    The handler detects its own content. `sniff_bytes` is the number of head bytes that `matches` needs, at most 8192.
    A handler with `sniff_bytes == 0` does not detect content, and the router never calls its `matches`.
    `matches` can use a maintained detector, such as `puremagic` in Python or the Rust `infer` crate.
    A ZIP-based format must look inside the container, not only at the `PK\\x03\\x04` signature.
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

    @property
    @abstractmethod
    def sniff_bytes(self) -> int: ...

    @abstractmethod
    def matches(self, head: bytes) -> bool:
        """Return `True` when `head`, the first bytes of a source, has the content format of this handler."""

    @abstractmethod
    async def render(
        self,
        source: ResourceSource,
        request: ResourceRequest,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource: ...
