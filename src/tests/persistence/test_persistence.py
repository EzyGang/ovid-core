import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelRequest, ModelResponse
from pydantic_ai.messages import TextPart as PydanticTextPart
from pydantic_ai.messages import ThinkingPart as PydanticThinkingPart
from pydantic_ai.messages import UserPromptPart as PydanticUserPromptPart
from pydantic_ai.usage import RequestUsage as PydanticRequestUsage

from ovid_core import MessageCodec, PersistenceError
from ovid_core.adapters.pydantic_ai import convert_message_from_pydantic, convert_message_to_pydantic
from tests.support.helpers import CONVERSATION_ID


def test_message_codec_round_trips_normalized_adapter_values() -> None:
    codec = MessageCodec()
    upstream = (
        ModelRequest(parts=(PydanticUserPromptPart('hello'),), conversation_id=str(CONVERSATION_ID)),
        ModelResponse(
            parts=(
                PydanticThinkingPart(
                    'private',
                    id='thinking-1',
                    signature='signature',
                    provider_name='test-provider',
                    provider_details={'encrypted_content': 'opaque'},
                ),
                PydanticTextPart('answer'),
            ),
            usage=PydanticRequestUsage(input_tokens=4, output_tokens=2),
            model_name='test-model',
            conversation_id=str(CONVERSATION_ID),
        ),
    )

    for message in upstream:
        normalized = convert_message_from_pydantic(message)
        payload = codec.encode(normalized)
        restored = convert_message_from_pydantic(convert_message_to_pydantic(codec.decode(payload)))

        assert b'"version"' not in payload
        assert restored == normalized


def test_message_codec_rejects_invalid_payloads_safely() -> None:
    codec = MessageCodec()
    for payload in (b'{"content":"secret-value"}', b'not-json'):
        with pytest.raises(PersistenceError, match='invalid') as error:
            codec.decode(payload)

        assert isinstance(error.value.__cause__, ValidationError)
        assert 'secret-value' not in str(error.value)
