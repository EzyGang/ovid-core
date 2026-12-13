import struct
from base64 import b64encode
from dataclasses import dataclass
from typing import Any

from ovid_core.messages.content import BinaryContent
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSource
from ovid_core.tools.base import ToolExecutionContext


_JPEG_FRAMES = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


class ImageInfo(BaseModel):
    media_type: str
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class ImageFormatHandler:
    id: str = 'ovid_core.image'
    media_types: tuple[str, ...] = ('image/png', 'image/jpeg', 'image/gif', 'image/webp')
    extensions: tuple[str, ...] = ('.png', '.jpg', '.jpeg', '.gif', '.webp')
    operations: tuple[str, ...] = ()
    sniff_bytes: int = 12

    def matches(self, head: bytes) -> bool:
        return _media_type(head) is not None

    async def render(
        self,
        source: ResourceSource,
        request: ResourceRequest,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource:
        del request, limits, context
        data = await source.read()
        image = inspect_image(data)
        if image is None:
            raise ResourceReadError('damaged', f'`{source.name}` has no readable PNG, JPEG, GIF, or WebP header')

        return Resource(
            text=f'{source.name} ({image.width}x{image.height})',
            files=(BinaryContent(data=b64encode(data), media_type=image.media_type),),
            content_type=image.media_type,
            metadata={'width': image.width, 'height': image.height},
        )


def inspect_image(data: bytes) -> ImageInfo | None:
    media_type = _media_type(data)
    if media_type is None:
        return None
    try:
        width, height = _size(media_type, data)
    except struct.error, ValueError:
        return None

    return ImageInfo(media_type=media_type, width=width, height=height)


def _media_type(head: bytes) -> str | None:
    if head.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if head.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if head.startswith((b'GIF87a', b'GIF89a')):
        return 'image/gif'
    if head.startswith(b'RIFF') and head[8:12] == b'WEBP':
        return 'image/webp'

    return None


def _size(media_type: str, data: bytes) -> tuple[int, int]:
    if media_type == 'image/png' and data[12:16] != b'IHDR':
        raise ValueError('The PNG image does not start with an IHDR chunk')
    if media_type == 'image/png':
        return struct.unpack_from('>II', data, 16)
    if media_type == 'image/gif':
        return struct.unpack_from('<HH', data, 6)
    if media_type == 'image/webp':
        return _webp_size(data)

    return _jpeg_size(data)


def _jpeg_size(data: bytes) -> tuple[int, int]:
    offset = 2
    while True:
        prefix, marker, length = struct.unpack_from('>BBH', data, offset)
        if prefix != 0xFF:
            raise ValueError('The JPEG image has no segment marker')
        if marker in _JPEG_FRAMES:
            height, width = struct.unpack_from('>HH', data, offset + 5)
            return width, height
        offset += 2 + length


def _webp_size(data: bytes) -> tuple[int, int]:
    chunk = data[12:16]
    if chunk == b'VP8X':
        width_low, width_high, height_low, height_high = struct.unpack_from('<HBHB', data, 24)
        return (width_low | width_high << 16) + 1, (height_low | height_high << 16) + 1
    if chunk == b'VP8L':
        (bits,) = struct.unpack_from('<I', data, 21)
        return (bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1
    if chunk == b'VP8 ':
        width, height = struct.unpack_from('<HH', data, 26)
        return width & 0x3FFF, height & 0x3FFF

    raise ValueError('The WebP image has no known bitmap chunk')
