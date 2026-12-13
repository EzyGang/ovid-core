from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image

from ovid_core.messages.content import BinaryContent
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSource
from ovid_core.tools.base import ToolExecutionContext


_FORMATS = ('PNG', 'JPEG', 'GIF', 'WEBP')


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
    sniff_bytes: int = 16

    def matches(self, head: bytes) -> bool:
        Image.init()
        accepts = (Image.OPEN[fmt][1] for fmt in _FORMATS)
        return any(accept is not None and accept(head) is True for accept in accepts)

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
    try:
        with Image.open(BytesIO(data), formats=_FORMATS) as image:
            return ImageInfo(media_type=str(image.get_format_mimetype()), width=image.width, height=image.height)
    except OSError:
        return None
