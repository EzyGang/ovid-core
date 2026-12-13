from io import BytesIO

import pytest
from PIL import Image
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core.agents import AgentFactory
from ovid_core.config import OvidConfig
from ovid_core.read.images import ImageFormatHandler, ImageInfo, inspect_image
from ovid_core.runtime.identifiers import ConversationId
from tests.support.agent_helpers import RuntimeFactory
from tests.support.resource_consumer import FakeFiles, HandlerCapability, read_definition


def _create_image(fmt: str, size: tuple[int, int] = (3, 2)) -> bytes:
    buffer = BytesIO()
    Image.new('RGB', size).save(buffer, fmt)
    return buffer.getvalue()


_PNG = _create_image('PNG')


@pytest.mark.parametrize(
    ('fmt', 'media_type'),
    (('PNG', 'image/png'), ('JPEG', 'image/jpeg'), ('GIF', 'image/gif'), ('WEBP', 'image/webp')),
)
def test_inspect_image_reads_the_type_and_size_from_the_header(fmt: str, media_type: str) -> None:
    data = _create_image(fmt, (7, 5))
    handler = ImageFormatHandler()

    assert inspect_image(data) == ImageInfo(media_type=media_type, width=7, height=5)
    assert handler.matches(data[: handler.sniff_bytes])


@pytest.mark.parametrize(
    'data',
    (
        b'',
        b'plain text',
        _PNG[:20],
        _create_image('JPEG')[:12],
        _create_image('GIF')[:8],
        _create_image('WEBP')[:20],
        _create_image('BMP'),
    ),
)
def test_inspect_image_gives_none_for_an_unreadable_header(data: bytes) -> None:
    assert inspect_image(data) is None


def test_the_handler_does_not_match_an_image_format_that_ovid_does_not_accept() -> None:
    assert not ImageFormatHandler().matches(_create_image('BMP')[:16])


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
