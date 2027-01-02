from datetime import UTC, datetime

import pytest
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai.messages import CompactionPart as PydanticCompactionPart
from pydantic_ai.messages import ModelRequest, ModelResponse
from pydantic_ai.messages import NativeToolCallPart as PydanticNativeToolCallPart
from pydantic_ai.messages import SystemPromptPart as PydanticSystemPromptPart
from pydantic_ai.messages import TextPart as PydanticTextPart
from pydantic_ai.messages import ThinkingPart as PydanticThinkingPart
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
from pydantic_ai.messages import ToolReturnPart as PydanticToolReturnPart
from pydantic_ai.messages import UserPromptPart as PydanticUserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RequestUsage as PydanticRequestUsage

from ovid_core import MessageCodec, ProviderError
from ovid_core.adapters.pydantic_ai import (
    convert_message_from_pydantic,
    convert_message_to_pydantic,
    convert_result_from_pydantic,
)
from ovid_core.messages import (
    AgentMessage,
    CompactionPart,
    MessagePart,
    NativeToolCallPart,
    OpaqueRequestPart,
    OpaqueResponsePart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.runtime import ConversationId, ResultMetadataEntry, RunId, RunResult
from ovid_core.usage import RequestUsage, Usage
from tests.support.helpers import CONVERSATION_ID, RUN_ID, make_request_usage


def test_normalized_message_role_invariants() -> None:
    usage = make_request_usage()
    with pytest.raises(ValidationError, match='opposite role'):
        AgentMessage(role='request', parts=(TextPart(content='wrong'),))
    with pytest.raises(ValidationError, match='only valid on response'):
        AgentMessage(role='request', parts=(UserPromptPart(content='hello'),), request_usage=usage)
    with pytest.raises(ValidationError, match='require request_usage'):
        AgentMessage(role='response', parts=(TextPart(content='hello'),))
    with pytest.raises(ValidationError, match='opposite role'):
        AgentMessage(role='response', parts=(UserPromptPart(content='wrong'),), request_usage=usage)


@pytest.mark.parametrize(
    ('upstream', 'part_types'),
    (
        (
            ModelRequest(
                parts=(
                    PydanticSystemPromptPart('system'),
                    PydanticUserPromptPart('hello'),
                    PydanticCompactionPart('application summary'),
                    PydanticToolReturnPart('lookup', {'found': True}, 'call-1'),
                ),
                run_id=str(RUN_ID),
                conversation_id=str(CONVERSATION_ID),
                instructions='instruction',
            ),
            (SystemPromptPart, UserPromptPart, CompactionPart, ToolReturnPart),
        ),
        (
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
                    PydanticCompactionPart(
                        id='compact-1',
                        provider_name='test-provider',
                        provider_details={'encrypted_content': 'opaque'},
                    ),
                    PydanticToolCallPart('lookup', {'key': 1}, 'call-1'),
                ),
                usage=PydanticRequestUsage(input_tokens=8, output_tokens=3, details={'reasoning_tokens': 1}),
                model_name='test-model',
                provider_name='test-provider',
                provider_response_id='response-1',
                provider_details={'compaction': True},
                finish_reason='tool_call',
                run_id=str(RUN_ID),
                conversation_id=str(CONVERSATION_ID),
            ),
            (ThinkingPart, TextPart, CompactionPart, ToolCallPart),
        ),
    ),
    ids=('request', 'response'),
)
def test_message_round_trips_through_the_adapter_and_the_codec(
    upstream: ModelRequest | ModelResponse, part_types: tuple[type[MessagePart], ...]
) -> None:
    codec = MessageCodec()
    normalized = convert_message_from_pydantic(upstream)
    payload = codec.encode(normalized)
    decoded = codec.decode(payload)

    assert b'"version"' not in payload
    assert convert_message_from_pydantic(convert_message_to_pydantic(decoded)) == normalized
    assert tuple(type(part) for part in normalized.parts) == part_types


def test_response_conversion_keeps_input_transformations_and_fallback_details() -> None:
    kept = {
        'input_transformations': [{'type': 'thinking_dropped', 'reason': 'prefix_binding_mismatch'}],
        'fallback': {'from': {'model': 'model-a'}, 'to': {'model': 'model-b'}, 'trigger': {'type': 'refusal'}},
    }
    upstream = ModelResponse(
        parts=(PydanticTextPart('answer'),),
        usage=PydanticRequestUsage(input_tokens=1, output_tokens=1),
        provider_details={**kept, 'speed': 'fast'},
    )

    normalized = convert_message_from_pydantic(upstream)
    restored = convert_message_to_pydantic(normalized)

    assert normalized.provider_details == kept
    assert isinstance(restored, ModelResponse)
    assert restored.provider_details == kept


def test_message_adapter_accepts_native_parts_and_rejects_invalid_identifiers_and_payloads() -> None:
    native = convert_message_from_pydantic(
        ModelResponse(
            parts=(PydanticNativeToolCallPart('native', tool_call_id='native-1'),),
            usage=PydanticRequestUsage(input_tokens=1, output_tokens=1),
        )
    )

    assert native.parts == (NativeToolCallPart(tool_name='native', tool_call_id='native-1'),)
    with pytest.raises(ProviderError, match='invalid message'):
        convert_message_from_pydantic(ModelRequest(parts=(), run_id='invalid'))
    corrupt_payloads = (
        AgentMessage(
            role='request',
            parts=(OpaqueRequestPart(part_kind='instruction-delta', payload={'part_kind': 'instruction-delta'}),),
        ),
        AgentMessage(
            role='response',
            parts=(OpaqueResponsePart(part_kind='speech', payload={'part_kind': 'speech'}),),
            timestamp=datetime.now(UTC),
            request_usage=make_request_usage(),
        ),
    )
    for corrupt_payload in corrupt_payloads:
        with pytest.raises(ProviderError, match='cannot be converted'):
            convert_message_to_pydantic(corrupt_payload)


def test_message_adapter_rejects_wrong_normalized_role_and_colliding_details() -> None:
    invalid_request = AgentMessage.model_construct(role='request', parts=(TextPart(content='wrong'),))
    with pytest.raises(ProviderError, match='cannot be converted'):
        convert_message_to_pydantic(invalid_request)

    invalid_response = AgentMessage.model_construct(
        role='response',
        parts=(UserPromptPart(content='wrong'),),
        request_usage=RequestUsage(),
        timestamp=datetime.now(UTC),
    )
    with pytest.raises(ProviderError, match='cannot be converted'):
        convert_message_to_pydantic(invalid_response)

    missing_timestamp = AgentMessage(
        role='response',
        parts=(TextPart(content='answer'),),
        request_usage=RequestUsage(),
    )
    with pytest.raises(ProviderError, match='cannot be converted'):
        convert_message_to_pydantic(missing_timestamp)

    duplicate_details = RequestUsage(
        provider_details={
            'one': {'same': 1},
            'two': {'same': 2},
        }
    )
    invalid_details = AgentMessage(
        role='response',
        parts=(TextPart(content='answer'),),
        request_usage=duplicate_details,
        timestamp=datetime.now(UTC),
    )
    with pytest.raises(ProviderError, match='cannot be converted'):
        convert_message_to_pydantic(invalid_details)


def test_result_adapter_redacts_invalid_metadata_errors() -> None:
    upstream = Agent(TestModel()).run_sync('hello', metadata={'api_key': 'secret'})

    with pytest.raises(ProviderError, match='invalid run result') as error:
        convert_result_from_pydantic(upstream)

    assert isinstance(error.value.__cause__, ValidationError)


def test_run_result_invariants_and_non_secret_metadata() -> None:
    request_usage = make_request_usage()
    response = AgentMessage(
        role='response',
        parts=(TextPart(content='answer'),),
        run_id=RUN_ID,
        conversation_id=CONVERSATION_ID,
        request_usage=request_usage,
    )
    usage = Usage.from_requests((request_usage,))
    metadata = ResultMetadataEntry(key='route', value='default')
    result = RunResult[str](
        output='answer',
        messages=(response,),
        history=(response,),
        usage=usage,
        run_id=RUN_ID,
        conversation_id=CONVERSATION_ID,
        metadata=(metadata,),
    )

    assert RunResult[str].model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError, match='secret values'):
        ResultMetadataEntry(key='api-key', value='secret')
    with pytest.raises(ValidationError, match='messages must end'):
        RunResult[str](
            output='answer',
            messages=(response,),
            history=(response.model_copy(update={'run_id': None}),),
            usage=usage,
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
        )
    with pytest.raises(ValidationError, match='metadata keys must be unique'):
        RunResult[str](
            output='answer',
            messages=(response,),
            usage=usage,
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            metadata=(metadata, metadata),
        )


def test_run_result_rejects_identity_and_usage_mismatches() -> None:
    request_usage = make_request_usage()
    other_run = RunId.new()
    other_conversation = ConversationId.new()
    response = AgentMessage(
        role='response',
        parts=(TextPart(content='answer'),),
        run_id=other_run,
        conversation_id=CONVERSATION_ID,
        request_usage=request_usage,
    )
    with pytest.raises(ValidationError, match='message run_id'):
        RunResult[str](
            output='answer',
            messages=(response,),
            usage=Usage.from_requests((request_usage,)),
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
        )

    response = response.model_copy(update={'run_id': RUN_ID, 'conversation_id': other_conversation})
    with pytest.raises(ValidationError, match='message conversation_id'):
        RunResult[str](
            output='answer',
            messages=(response,),
            usage=Usage.from_requests((request_usage,)),
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
        )

    response = response.model_copy(update={'conversation_id': CONVERSATION_ID})
    with pytest.raises(ValidationError, match='result usage'):
        RunResult[str](
            output='answer',
            messages=(response,),
            usage=Usage(),
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
        )
