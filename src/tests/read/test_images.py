import struct

import pytest
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core.agents import AgentFactory
from ovid_core.config import OvidConfig
from ovid_core.read.images import ImageFormatHandler, ImageInfo, inspect_image
from ovid_core.runtime.identifiers import ConversationId
from tests.support.agent_helpers import RuntimeFactory
from tests.support.resource_consumer import FakeFiles, HandlerCapability, read_definition


_PNG = b'\x89PNG\r\n\x1a\n' + struct.pack('>I', 13) + b'IHDR' + struct.pack('>II', 3, 2) + b'\x08\x02\x00\x00\x00'
_JPEG = b'\xff\xd8\xff\xe0' + struct.pack('>H', 4) + b'JF' + b'\xff\xc0' + struct.pack('>HBHH', 11, 8, 5, 7)
_WEBP = b'RIFF\x00\x00\x00\x00WEBP'


@pytest.mark.parametrize(
    ('data', 'expected'),
    (
        (_PNG, ImageInfo(media_type='image/png', width=3, height=2)),
        (_JPEG, ImageInfo(media_type='image/jpeg', width=7, height=5)),
        (b'GIF89a' + struct.pack('<HH', 4, 6), ImageInfo(media_type='image/gif', width=4, height=6)),
        (
            _WEBP + b'VP8X\x0a\x00\x00\x00\x00\x00\x00\x00' + (299).to_bytes(3, 'little') + (149).to_bytes(3, 'little'),
            ImageInfo(media_type='image/webp', width=300, height=150),
        ),
        (
            _WEBP + b'VP8L\x05\x00\x00\x00\x2f' + struct.pack('<I', 9 | 19 << 14),
            ImageInfo(media_type='image/webp', width=10, height=20),
        ),
        (
            _WEBP + b'VP8 \x0a\x00\x00\x00\x00\x00\x00\x9d\x01\x2a' + struct.pack('<HH', 640, 480),
            ImageInfo(media_type='image/webp', width=640, height=480),
        ),
    ),
)
def test_inspect_image_reads_the_type_and_size_from_the_header(data: bytes, expected: ImageInfo) -> None:
    assert inspect_image(data) == expected
    assert ImageFormatHandler().matches(data[:12])


@pytest.mark.parametrize(
    'data',
    (
        b'plain text',
        b'\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIDAT',
        b'GIF89a\x01',
        b'\xff\xd8\xff\xe0\x00\x04JF\x00\xc0\x00\x11',
        b'\xff\xd8\xff',
        _WEBP + b'ALPH',
    ),
)
def test_inspect_image_gives_none_for_an_unreadable_header(data: bytes) -> None:
    assert inspect_image(data) is None


async def test_an_extended_image_capability_returns_the_image_of_a_read_to_the_model() -> None:
    paths = ('shot.png', 'broken.png')
    returns: list[ToolReturnPart] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        returns[:] = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        if len(returns) < len(paths):
            return ModelResponse(parts=(ToolCallPart('read', {'path': paths[len(returns)]}, f'read-{len(returns)}'),))

        return ModelResponse(parts=(TextPart('done'),))

    factory = AgentFactory(
        config=OvidConfig.model_validate({'models': {'primary': {'provider': 'test', 'model': 'primary'}}}),
        model_factory=RuntimeFactory({'primary': FunctionModel(respond)}),
        resource_schemes=(FakeFiles({'shot.png': _PNG, 'broken.png': b'not an image'}),),
    )
    prepared = await factory.prepare(read_definition())
    images = HandlerCapability(id='images', formats=(ImageFormatHandler(),))
    agent = factory.build_prepared(factory.extend_prepared(prepared, (images,)))

    result = await agent.run('Read the images.', deps=None, conversation_id=ConversationId.new())

    image, broken = returns
    assert result.output == 'done'
    assert image.model_response_str().endswith('shot.png (3x2)')
    assert [(file.data, file.media_type) for file in image.files if isinstance(file, BinaryContent)] == [
        (_PNG, 'image/png')
    ]
    assert len(image.files) == 1
    assert broken.model_response_str() == (
        'Cannot read `broken.png` (damaged): `broken.png` has no readable PNG, JPEG, GIF, or WebP header'
    )
