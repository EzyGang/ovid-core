from abc import abstractmethod
from typing import Any, Literal, Protocol, Self

from pydantic import Field, JsonValue, NonNegativeInt, PositiveInt, model_validator

from ovid_core.messages.content import ToolFile
from ovid_core.models import BaseModel


type ResourceBacking = Literal['file', 'virtual', 'remote']
type ResourceSelectors = Literal['lines', 'none', 'opaque']
type ResourceReadTier = Literal['automatic', 'ask']


class ResourceSpec(BaseModel):
    """Declare how the resources of one scheme exist, how the router peels selectors, and who approves reads.

    `read_tier` is `ask` for a `remote` scheme and `automatic` for the other backings, unless the handler sets it.
    """

    backing: ResourceBacking
    selectors: ResourceSelectors = 'none'
    immutable: bool = False
    read_tier: ResourceReadTier = 'automatic'

    @model_validator(mode='before')
    @classmethod
    def default_read_tier(cls, data: dict[str, Any]) -> dict[str, Any]:
        return {'read_tier': 'ask' if data.get('backing') == 'remote' else 'automatic', **data}


class ResourceRequest(BaseModel):
    """Select one window of a resource.

    `offset` is the first line, page, or row, counted from 1. `limit` is the number of lines, pages, or rows.
    """

    offset: PositiveInt | None = None
    limit: PositiveInt | None = None
    sheet: str | None = None
    operation: str | None = None


class ResourceLimits(BaseModel):
    input_bytes: PositiveInt = 20 * 1024 * 1024
    pages: PositiveInt = 20
    rows: PositiveInt = 200
    columns: PositiveInt = 50
    file_bytes: PositiveInt = 5 * 1024 * 1024
    output_chars: PositiveInt = 50_000


class Resource(BaseModel):
    """Give the content of one resource window to the `read` tool.

    Set `data` and a binary `content_type` to send bytes to the format handler for that type.
    Leave `offset` as `None` to let the router select the line window of `text` and cut it to `output_chars`.
    Set `offset` when the handler selected the window itself, in lines, pages, or rows. The handler should keep the
    text within `output_chars`. For a framed resource, the router cuts a longer text as a safety net and sets
    `over_limit`. It keeps the `offset` and `next_offset` of the handler.
    Set `framed` to `False` when `text` is a complete presentation that names its own continuation. The `read` tool
    then returns the text without the URL, content type, and window header. An unframed resource must set `offset`,
    and its handler must keep the text within `output_chars`, because the router does not cut it.
    `immutable` is `None` to use the scheme default. The router sets `truncated`, `dropped_files`, and `over_limit`.
    `tag` is the version of a text file that the edit tools take. The `read` tool gives it only to a script.
    """

    text: str = ''
    data: bytes | None = None
    files: tuple[ToolFile, ...] = ()
    content_type: str = Field(default='text/plain', min_length=1)
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    immutable: bool | None = None
    offset: PositiveInt | None = None
    next_offset: PositiveInt | None = None
    total: NonNegativeInt | None = None
    truncated: bool = False
    tag: str | None = None
    dropped_files: NonNegativeInt = 0
    over_limit: bool = False
    framed: bool = True

    @model_validator(mode='after')
    def require_handler_window(self) -> Self:
        if not self.framed and self.offset is None:
            raise ValueError('An unframed resource must select its own window with offset')
        return self


class ResourceStream(Protocol):
    """Read the bytes of one source lazily. Creating the stream must not read the source."""

    @abstractmethod
    async def read_head(self, size: int) -> bytes:
        """Return at most `size` bytes from the start without reading the rest of the source."""

    @abstractmethod
    async def read(self) -> bytes:
        """Return all bytes of the source."""


class ResourceSource:
    """Give the bytes of one local file or of one scheme resource to a format handler."""

    def __init__(self, *, name: str, size: int, data: bytes | ResourceStream, media_type: str | None = None) -> None:
        self.name = name
        self.size = size
        self.media_type = media_type
        self._data = data

    async def read_head(self, size: int) -> bytes:
        """Return at most `size` bytes from the start. A later `read()` still returns all bytes."""
        if isinstance(self._data, bytes):
            return self._data[:size]

        return await self._data.read_head(size)

    async def read(self) -> bytes:
        """Return all bytes. The first call reads a stream, and later calls return the same bytes."""
        if not isinstance(self._data, bytes):
            self._data = await self._data.read()

        return self._data
