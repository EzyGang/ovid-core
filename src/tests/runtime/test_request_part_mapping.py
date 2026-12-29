from dataclasses import replace

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import LoadCapabilityReturnPart, ModelRequest, RetryFeedbackPart, RetryInfo
from pydantic_ai.messages import ToolReturnPart as PydanticToolReturnPart

from ovid_core.adapters.pydantic_ai import convert_message_from_pydantic, convert_message_to_pydantic
from ovid_core.messages import AgentMessage, CapabilityLoadReturnPart


@pytest.mark.parametrize(
    ('stored', 'expected'),
    (
        (
            {'kind': 'retry_prompt', 'content': 'Try again.', 'tool_name': 'lookup', 'tool_call_id': 'call-1'},
            PydanticToolReturnPart('lookup', 'Try again.', 'call-1', outcome='retried'),
        ),
        (
            {'kind': 'retry_prompt', 'content': 'Try again.', 'tool_call_id': 'call-1'},
            RetryFeedbackPart('Try again.', retry=RetryInfo(cause='model_retry')),
        ),
    ),
)
def test_stored_retry_prompt_converts_to_the_current_retry_part(
    stored: dict[str, JsonValue],
    expected: PydanticToolReturnPart | RetryFeedbackPart,
) -> None:
    message = AgentMessage.model_validate({'role': 'request', 'parts': [stored]})

    (restored,) = convert_message_to_pydantic(message).parts

    assert replace(restored, timestamp=expected.timestamp) == expected


def test_capability_load_return_maps_message_and_stored_instructions() -> None:
    upstream = ModelRequest(
        parts=(LoadCapabilityReturnPart(content={'message': "Capability 'notes' loaded."}, tool_call_id='load-1'),)
    )
    stored = AgentMessage.model_validate(
        {
            'role': 'request',
            'parts': [{'kind': 'capability_load_return', 'instructions': 'Keep notes.', 'tool_call_id': 'load-0'}],
        }
    )

    normalized = convert_message_from_pydantic(upstream)
    (restored,) = convert_message_to_pydantic(normalized).parts
    (legacy,) = convert_message_to_pydantic(stored).parts

    assert normalized.parts == (CapabilityLoadReturnPart(message="Capability 'notes' loaded.", tool_call_id='load-1'),)
    assert isinstance(restored, LoadCapabilityReturnPart)
    assert restored.content == {'message': "Capability 'notes' loaded."}
    assert isinstance(legacy, LoadCapabilityReturnPart)
    assert legacy.content == {'instructions': 'Keep notes.'}
