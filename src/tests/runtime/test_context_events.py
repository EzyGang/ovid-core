from dataclasses import FrozenInstanceError
from uuid import UUID

import pytest
from pydantic import TypeAdapter, ValidationError

from ovid_core import (
    AgentConstructionError,
    AgentTimeoutError,
    ConfigurationError,
    ContextWindowError,
    CredentialError,
    ModelResolutionError,
    OvidCoreError,
    PluginError,
    ProviderError,
    ProviderFailureKind,
    ToolError,
    TransportError,
    UsageLimitError,
)
from ovid_core.errors import ErrorCode
from ovid_core.runtime import (
    AgentEvent,
    ConversationId,
    ModelRequestStartedEvent,
    RunCompletedEvent,
    RunContext,
    RunDeferredEvent,
    RunFailedEvent,
    RunId,
    RunStartedEvent,
    TextDeltaEvent,
    ToolCallEvent,
    ToolDeferredEvent,
    ToolResultEvent,
    UsageUpdateEvent,
)
from ovid_core.runtime.events import CapabilityEvent, ProviderRetryEvent, ThinkingDeltaEvent, ToolProgressEvent
from ovid_core.usage import Usage
from tests.support.helpers import CONVERSATION_ID, RUN_ID, make_request_usage


def test_identifiers_generate_validate_and_serialize() -> None:
    run_id = RunId.new()
    conversation_id = ConversationId.new()

    assert RunId.model_validate_json(run_id.model_dump_json()) == run_id
    assert ConversationId.model_validate_json(conversation_id.model_dump_json()) == conversation_id
    assert UUID(str(run_id)) == run_id.root
    assert UUID(str(conversation_id)) == conversation_id.root
    with pytest.raises(ValidationError):
        RunId('not-a-uuid')


def test_run_context_is_typed_immutable_and_has_zero_usage() -> None:
    context = RunContext(deps={'tenant': 'test'}, run_id=RUN_ID, conversation_id=CONVERSATION_ID)

    assert context.deps == {'tenant': 'test'}
    assert context.usage == Usage()
    with pytest.raises(FrozenInstanceError):
        context.usage = Usage.from_requests((make_request_usage(),))


def test_narrow_error_types_share_core_base() -> None:
    errors = (
        ConfigurationError(),
        CredentialError(),
        ProviderError(),
        ModelResolutionError(),
        AgentConstructionError(),
        ToolError(),
        PluginError(),
        TransportError(),
    )

    assert all(isinstance(error, OvidCoreError) for error in errors)


@pytest.mark.parametrize(
    ('error', 'code', 'retryable'),
    [
        (ProviderError(failure_kind=ProviderFailureKind.UNAVAILABLE), 'provider_unavailable', True),
        (ProviderError(failure_kind=ProviderFailureKind.INVALID_REQUEST), 'provider_invalid_request', False),
        (ProviderError(), 'provider_error', False),
        (CredentialError(), 'provider_auth', False),
        (AgentTimeoutError(), 'timeout', True),
        (UsageLimitError(), 'usage_limit', False),
        (ContextWindowError(), 'context_window', False),
        (ConfigurationError(), 'internal', False),
    ],
)
def test_errors_carry_a_stable_code_and_retry_hint(error: OvidCoreError, code: str, retryable: bool) -> None:
    assert (error.code, error.code.retryable) == (code, retryable)


def test_run_failed_details_drop_secret_keys() -> None:
    event = RunFailedEvent(
        run_id=RUN_ID,
        conversation_id=CONVERSATION_ID,
        sequence=0,
        error_type='ProviderError',
        message='Provider request failed',
        details={'status_code': 401, 'Api-Key': 'sk-test', 'authorization_header': 'Bearer test'},
    )

    assert event.details == {'status_code': 401}


def test_all_normalized_events_serialize_through_discriminated_union() -> None:
    usage = Usage()
    events = (
        RunStartedEvent(run_id=RUN_ID, conversation_id=CONVERSATION_ID, sequence=0),
        ModelRequestStartedEvent(run_id=RUN_ID, conversation_id=CONVERSATION_ID, sequence=1, request_index=0),
        TextDeltaEvent(run_id=RUN_ID, conversation_id=CONVERSATION_ID, sequence=2, content='hi'),
        ToolCallEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=3,
            tool_name='lookup',
            arguments={'key': 'value'},
            tool_call_id='call-1',
        ),
        ToolResultEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=4,
            tool_name='lookup',
            content={'found': True},
            tool_call_id='call-1',
        ),
        ToolDeferredEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=5,
            tool_name='delete',
            arguments={'path': 'notes.txt'},
            tool_call_id='call-2',
            deferral_kind='approval',
            reason='Deletes files',
        ),
        UsageUpdateEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=6,
            usage=usage,
            request_usage=make_request_usage(),
        ),
        RunCompletedEvent(run_id=RUN_ID, conversation_id=CONVERSATION_ID, sequence=7, usage=usage),
        RunDeferredEvent(run_id=RUN_ID, conversation_id=CONVERSATION_ID, sequence=8, usage=usage),
        RunFailedEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=9,
            error_type='provider_error',
            message='request failed',
            code=ErrorCode.PROVIDER_UNAVAILABLE,
            retryable=True,
            details={'status_code': 503},
            persisted=True,
        ),
        ThinkingDeltaEvent(run_id=RUN_ID, conversation_id=CONVERSATION_ID, sequence=10, content='plan'),
        ToolProgressEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=11,
            tool_call_id='call-1',
            tool_name='lookup',
            message='50%',
            progress=0.5,
            data={'step': 1},
        ),
        CapabilityEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=12,
            capability_id='audit',
            event='audit.checked',
            payload={'verdict': 'clean'},
        ),
        ProviderRetryEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=13,
            attempt=1,
            delay_seconds=0.5,
            failure_kind='ModelUnavailableError',
        ),
        ToolCallEvent(
            run_id=RUN_ID,
            conversation_id=CONVERSATION_ID,
            sequence=14,
            tool_name='web_search',
            arguments={'query': 'ovid'},
            tool_call_id='native-1',
            native=True,
        ),
    )
    adapter = TypeAdapter(AgentEvent)

    assert tuple(adapter.validate_json(adapter.dump_json(event)) for event in events) == events
