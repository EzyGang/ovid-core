from typing import Annotated, Literal

from pydantic import Field, JsonValue, NonNegativeFloat, NonNegativeInt, PositiveInt, field_validator

from ovid_core.errors import ErrorCode
from ovid_core.messages.models import ToolCallData, ToolReturnData
from ovid_core.models import BaseModel
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import _is_secret_key
from ovid_core.tools.deferred import DeferredToolKind
from ovid_core.usage.models import RequestUsage, Usage


class EventIdentity(BaseModel):
    run_id: RunId
    conversation_id: ConversationId
    sequence: NonNegativeInt


class RunStartedEvent(EventIdentity):
    kind: Literal['run_started'] = 'run_started'


class ModelRequestStartedEvent(EventIdentity):
    kind: Literal['model_request_started'] = 'model_request_started'
    request_index: NonNegativeInt


class TextDeltaEvent(EventIdentity):
    kind: Literal['text_delta'] = 'text_delta'
    content: str


class ThinkingDeltaEvent(EventIdentity):
    kind: Literal['thinking_delta'] = 'thinking_delta'
    content: str


class ToolCallEvent(ToolCallData, EventIdentity):
    kind: Literal['tool_call'] = 'tool_call'
    native: bool = False


class ToolResultEvent(ToolReturnData, EventIdentity):
    kind: Literal['tool_result'] = 'tool_result'
    native: bool = False


class ToolProgressEvent(EventIdentity):
    kind: Literal['tool_progress'] = 'tool_progress'
    tool_call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    message: str
    progress: float | None = None
    data: JsonValue = None


class CapabilityEvent(EventIdentity):
    kind: Literal['capability_event'] = 'capability_event'
    capability_id: str | None = None
    event: str
    payload: JsonValue = None
    tool_call_id: str | None = None
    tool_name: str | None = None


class ProviderRetryEvent(EventIdentity):
    kind: Literal['provider_retry'] = 'provider_retry'
    attempt: PositiveInt
    delay_seconds: NonNegativeFloat
    failure_kind: str = Field(min_length=1)
    cycle: PositiveInt | None = None


class ToolDeferredEvent(EventIdentity):
    kind: Literal['tool_deferred'] = 'tool_deferred'
    tool_call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, JsonValue]
    deferral_kind: DeferredToolKind
    reason: str | None = None
    metadata: dict[str, JsonValue] | None = None


class UsageUpdateEvent(EventIdentity):
    kind: Literal['usage_update'] = 'usage_update'
    usage: Usage
    request_usage: RequestUsage | None = None
    is_final: bool = False


class RunCompletedEvent(EventIdentity):
    kind: Literal['run_completed'] = 'run_completed'
    usage: Usage


class RunDeferredEvent(EventIdentity):
    kind: Literal['run_deferred'] = 'run_deferred'
    usage: Usage


class RunFailedEvent(EventIdentity):
    kind: Literal['run_failed'] = 'run_failed'
    error_type: str = Field(min_length=1)
    message: str = Field(min_length=1)
    code: ErrorCode = ErrorCode.INTERNAL
    retryable: bool = False
    details: dict[str, JsonValue] = {}
    persisted: bool = False

    @field_validator('details')
    @classmethod
    def drop_secret_keys(cls, details: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return {key: value for key, value in details.items() if not _is_secret_key(key)}


class MessagesEnqueuedEvent(EventIdentity):
    kind: Literal['messages_enqueued'] = 'messages_enqueued'
    enqueue_id: str = Field(min_length=1)


AgentEvent = Annotated[
    RunStartedEvent
    | ModelRequestStartedEvent
    | TextDeltaEvent
    | ThinkingDeltaEvent
    | ToolCallEvent
    | ToolResultEvent
    | ToolProgressEvent
    | ToolDeferredEvent
    | CapabilityEvent
    | ProviderRetryEvent
    | MessagesEnqueuedEvent
    | UsageUpdateEvent
    | RunCompletedEvent
    | RunDeferredEvent
    | RunFailedEvent,
    Field(discriminator='kind'),
]
