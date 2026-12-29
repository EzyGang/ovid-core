from collections.abc import Iterator
from dataclasses import fields
from typing import Any, TypedDict

from pydantic_ai.messages import (
    AgentStreamEvent,
    BaseToolCallPart,
    EnqueuedMessagesEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelResponsePart,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    UnknownCapabilityEvent,
)
from pydantic_ai.messages import CapabilityEvent as PydanticCapabilityEvent
from pydantic_core import to_jsonable_python

from ovid_core.adapters.pydantic_ai._events import (
    OvidCapabilityToolEvent,
    OvidCapabilityToolProgress,
    OvidProviderRetry,
    OvidToolEvent,
    OvidToolProgress,
    OvidUsageUpdate,
)
from ovid_core.adapters.pydantic_ai._request_parts import (
    get_tool_content_from_pydantic,
    get_tool_metadata_from_pydantic,
)
from ovid_core.adapters.pydantic_ai._response_parts import convert_native_tool_return_from_pydantic
from ovid_core.errors import OvidCoreError
from ovid_core.redaction import SecretRedactor, StreamRedactor
from ovid_core.runtime.events import (
    AgentEvent,
    CapabilityEvent,
    MessagesEnqueuedEvent,
    ModelRequestStartedEvent,
    ProviderRetryEvent,
    RunCompletedEvent,
    RunDeferredEvent,
    RunFailedEvent,
    RunStartedEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallEvent,
    ToolDeferredEvent,
    ToolProgressEvent,
    ToolResultEvent,
    UsageUpdateEvent,
)
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.redaction import redact_event
from ovid_core.runtime.results import DeferredRunResult, RunResult


class _EventIdentity(TypedDict):
    run_id: RunId
    conversation_id: ConversationId
    sequence: int


class StreamEventTranslator:
    """Translate the Pydantic AI events of one run to redacted Ovid events, and number them.

    The model text has its own redactors, because two deltas can split a secret.
    """

    def __init__(
        self, *, run_id: RunId, conversation_id: ConversationId, stream_thinking: bool, redactor: SecretRedactor
    ) -> None:
        self._run_id = run_id
        self._conversation_id = conversation_id
        self._stream_thinking = stream_thinking
        self._redactor = redactor
        self._sequence = 0
        self._request_index = 0
        self._expect_request = True
        self._native: set[tuple[str, str]] = set()
        self._text, self._thinking = StreamRedactor(redactor), StreamRedactor(redactor)

    def build_run_started(self) -> RunStartedEvent:
        return RunStartedEvent(**self._identify())

    def translate(self, event: AgentStreamEvent) -> tuple[AgentEvent, ...]:
        return tuple(redact_event(translated, self._redactor) for translated in self._translate(event))

    def translate_provider_retry(self, event: OvidProviderRetry) -> ProviderRetryEvent:
        return ProviderRetryEvent(
            **self._identify(),
            attempt=event.attempt,
            delay_seconds=event.delay_seconds,
            failure_kind=event.failure_kind,
            cycle=event.cycle,
        )

    def translate_error(self, error: OvidCoreError) -> tuple[AgentEvent, ...]:
        held = tuple(self._flush_text())
        failure = RunFailedEvent(
            **self._identify(),
            error_type=type(error).__name__,
            message=str(error),
            code=error.code,
            retryable=error.code.retryable,
            details=error.details,
        )

        return (*held, redact_event(failure, self._redactor))

    def translate_result(self, result: RunResult[Any] | DeferredRunResult) -> tuple[AgentEvent, ...]:
        requests = [
            message.request_usage for message in result.history or result.messages if message.role == 'response'
        ]
        deferred = self._build_deferred_events(result) if isinstance(result, DeferredRunResult) else ()
        usage_update = UsageUpdateEvent(
            **self._identify(),
            usage=result.usage,
            request_usage=requests[-1] if requests else None,
            is_final=True,
        )
        terminal_type = RunDeferredEvent if isinstance(result, DeferredRunResult) else RunCompletedEvent

        return (*deferred, usage_update, terminal_type(**self._identify(), usage=result.usage))

    def _identify(self) -> _EventIdentity:
        """Return the common fields of the next event."""
        sequence = self._sequence
        self._sequence += 1

        return _EventIdentity(run_id=self._run_id, conversation_id=self._conversation_id, sequence=sequence)

    def _translate(self, event: AgentStreamEvent) -> Iterator[AgentEvent]:
        match event:
            case PartStartEvent():
                yield from self._translate_part_start(event.part)
            case PartDeltaEvent(delta=TextPartDelta() as delta):
                yield from self._build_text_events(self._text.feed(delta.content_delta))
            case PartDeltaEvent(delta=ThinkingPartDelta() as delta):
                yield from self._build_thinking_events(self._thinking.feed(delta.content_delta or ''))
            case PartEndEvent():
                yield from self._flush_text()
                if isinstance(event.part, NativeToolCallPart) and self._is_first_native(event.part):
                    yield self._build_tool_call(event.part, native=True)
            case FunctionToolCallEvent() if event.part.tool_name and event.part.tool_call_id:
                yield self._build_tool_call(event.part, native=False)
            case FunctionToolResultEvent():
                yield from self._translate_tool_result(event)
            case OvidToolProgress() | OvidCapabilityToolProgress():
                yield from self._translate_progress(event)
            case OvidToolEvent() | OvidCapabilityToolEvent():
                yield self._translate_tool_event(event)
            case OvidProviderRetry():
                # `ProviderRetryRelay` delivered the event when it was emitted, so this later copy is a duplicate.
                return
            case OvidUsageUpdate():
                yield UsageUpdateEvent(**self._identify(), usage=event.usage, request_usage=event.request_usage)
            case PydanticCapabilityEvent():
                yield self._translate_capability_event(event)
            case EnqueuedMessagesEvent():
                yield MessagesEnqueuedEvent(**self._identify(), enqueue_id=event.enqueue_id)

    def _translate_part_start(self, part: ModelResponsePart) -> Iterator[AgentEvent]:
        yield from self._flush_text()
        if self._expect_request:
            yield ModelRequestStartedEvent(**self._identify(), request_index=self._request_index)
            self._request_index += 1
            self._expect_request = False
        match part:
            case TextPart():
                yield from self._build_text_events(self._text.feed(part.content))
            case ThinkingPart():
                yield from self._build_thinking_events(self._thinking.feed(part.content))
            case NativeToolReturnPart() if self._is_first_native(part):
                value = convert_native_tool_return_from_pydantic(part)
                yield ToolResultEvent(
                    **self._identify(),
                    tool_name=value.tool_name,
                    content=value.content,
                    tool_call_id=value.tool_call_id,
                    outcome=value.outcome,
                    metadata=value.metadata,
                    native=True,
                )

    def _flush_text(self) -> Iterator[AgentEvent]:
        """Give the held end of the text when a part ends."""
        yield from self._build_thinking_events(self._thinking.flush())
        yield from self._build_text_events(self._text.flush())

    def _build_text_events(self, content: str) -> Iterator[TextDeltaEvent]:
        if content:
            yield TextDeltaEvent(**self._identify(), content=content)

    def _build_thinking_events(self, content: str) -> Iterator[ThinkingDeltaEvent]:
        if content and self._stream_thinking:
            yield ThinkingDeltaEvent(**self._identify(), content=content)

    def _build_tool_call(self, part: BaseToolCallPart, *, native: bool) -> ToolCallEvent:
        return ToolCallEvent(
            **self._identify(),
            tool_name=part.tool_name,
            arguments=part.args,
            tool_call_id=part.tool_call_id,
            native=native,
        )

    def _is_first_native(self, part: NativeToolCallPart | NativeToolReturnPart) -> bool:
        """Return `False` for a part without a name or call ID, and for a part that the stream already sent.

        A provider can send a part again at the same index to replace it, and then the part ends twice.
        """
        key = (part.part_kind, part.tool_call_id)
        if not (part.tool_name and part.tool_call_id) or key in self._native:
            return False

        self._native.add(key)
        return True

    def _translate_tool_result(self, event: FunctionToolResultEvent) -> Iterator[ToolResultEvent]:
        self._expect_request = True
        part = event.part
        if part.tool_name and part.tool_call_id:
            yield ToolResultEvent(
                **self._identify(),
                tool_name=part.tool_name,
                content=get_tool_content_from_pydantic(part)[0],
                tool_call_id=part.tool_call_id,
                outcome=part.outcome,
                metadata=get_tool_metadata_from_pydantic(part),
            )

    def _translate_progress(self, event: OvidToolProgress | OvidCapabilityToolProgress) -> Iterator[ToolProgressEvent]:
        if event.tool_call_id and event.tool_name:
            yield ToolProgressEvent(
                **self._identify(),
                tool_call_id=event.tool_call_id,
                tool_name=event.tool_name,
                message=event.message,
                progress=event.progress,
                data=event.detail,
            )

    def _translate_tool_event(self, event: OvidToolEvent | OvidCapabilityToolEvent) -> CapabilityEvent:
        return CapabilityEvent(
            **self._identify(),
            capability_id=event.owner_capability_id,
            event=event.event,
            payload=event.payload,
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
        )

    def _translate_capability_event(self, event: PydanticCapabilityEvent) -> CapabilityEvent:
        attribution = {'kind', 'capability_id', 'tool_call_id', 'tool_name', 'event_kind'}
        value = (
            event.data
            if isinstance(event, UnknownCapabilityEvent)
            else {field.name: getattr(event, field.name) for field in fields(event) if field.name not in attribution}
        )

        return CapabilityEvent(
            **self._identify(),
            capability_id=event.capability_id,
            event=event.kind,
            payload=to_jsonable_python(value, bytes_mode='base64', fallback=lambda _: None),
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
        )

    def _build_deferred_events(self, result: DeferredRunResult) -> tuple[ToolDeferredEvent, ...]:
        return tuple(
            ToolDeferredEvent(
                **self._identify(),
                tool_call_id=request.tool_call_id,
                tool_name=request.tool_name,
                arguments=request.arguments,
                deferral_kind=request.kind,
                reason=request.approval.reason if request.approval is not None else None,
                metadata=request.metadata,
            )
            for request in result.requests.calls
        )
