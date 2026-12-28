from dataclasses import fields

from pydantic_ai.messages import (
    AgentStreamEvent,
    EnqueuedMessagesEvent,
    ModelResponsePart,
    ModelResponsePartDelta,
    NativeToolCallPart,
    NativeToolReturnPart,
    PartDeltaEvent,
    PartEndEvent,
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
from ovid_core.adapters.pydantic_ai._response_parts import convert_native_tool_return_from_pydantic
from ovid_core.redaction import SecretRedactor, StreamRedactor
from ovid_core.runtime.events import (
    AgentEvent,
    CapabilityEvent,
    MessagesEnqueuedEvent,
    ProviderRetryEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallEvent,
    ToolProgressEvent,
    ToolResultEvent,
    UsageUpdateEvent,
)
from ovid_core.runtime.identifiers import ConversationId, RunId


class StreamEventTranslator:
    """Translate the stream events that need no run state, and number every event of the stream.

    It also redacts the text of the model, because two deltas can split a secret.
    """

    def __init__(
        self, *, run_id: RunId, conversation_id: ConversationId, stream_thinking: bool, redactor: SecretRedactor
    ) -> None:
        self._run_id = run_id
        self._conversation_id = conversation_id
        self._stream_thinking = stream_thinking
        self._sequence = 1
        self._native: set[tuple[str, str]] = set()
        self._text, self._thinking = StreamRedactor(redactor), StreamRedactor(redactor)

    def allocate_sequence(self) -> int:
        sequence = self._sequence
        self._sequence += 1

        return sequence

    def translate_part_start(self, part: ModelResponsePart) -> tuple[AgentEvent, ...]:
        if isinstance(part, TextPart):
            return self._build_text_events(self._text.feed(part.content))
        if isinstance(part, ThinkingPart):
            return self._build_text_events(self._thinking.feed(part.content), ThinkingDeltaEvent)
        if isinstance(part, NativeToolReturnPart):
            return self._translate_native_result(part)

        return ()

    def translate(self, event: AgentStreamEvent) -> tuple[AgentEvent, ...]:
        if isinstance(event, PartDeltaEvent):
            return self._translate_delta(event.delta)
        if isinstance(event, PartEndEvent):
            native = self._translate_native_call(event.part) if isinstance(event.part, NativeToolCallPart) else ()
            return (*self.flush_text(), *native)
        if isinstance(event, OvidToolProgress | OvidCapabilityToolProgress):
            return self._translate_progress(event)
        if isinstance(event, OvidToolEvent | OvidCapabilityToolEvent):
            return (self._translate_tool_event(event),)
        if isinstance(event, OvidProviderRetry):
            # `ProviderRetryRelay` delivered the event when it was emitted, so this later copy is a duplicate.
            return ()
        if isinstance(event, OvidUsageUpdate):
            return (
                UsageUpdateEvent(
                    run_id=self._run_id,
                    conversation_id=self._conversation_id,
                    sequence=self.allocate_sequence(),
                    usage=event.usage,
                    request_usage=event.request_usage,
                ),
            )
        if isinstance(event, PydanticCapabilityEvent):
            return (self._translate_capability_event(event),)
        if isinstance(event, EnqueuedMessagesEvent):
            return (
                MessagesEnqueuedEvent(
                    run_id=self._run_id,
                    conversation_id=self._conversation_id,
                    sequence=self.allocate_sequence(),
                    enqueue_id=event.enqueue_id,
                ),
            )

        return ()

    def flush_text(self) -> tuple[AgentEvent, ...]:
        """Return the held end of the text when a part ends."""
        thinking = self._build_text_events(self._thinking.flush(), ThinkingDeltaEvent)
        return (*thinking, *self._build_text_events(self._text.flush()))

    def _translate_delta(self, delta: ModelResponsePartDelta) -> tuple[AgentEvent, ...]:
        if isinstance(delta, TextPartDelta):
            return self._build_text_events(self._text.feed(delta.content_delta))
        if isinstance(delta, ThinkingPartDelta):
            return self._build_text_events(self._thinking.feed(delta.content_delta or ''), ThinkingDeltaEvent)

        return ()

    def _build_text_events(
        self, content: str, kind: type[TextDeltaEvent | ThinkingDeltaEvent] = TextDeltaEvent
    ) -> tuple[AgentEvent, ...]:
        if not content or (kind is ThinkingDeltaEvent and not self._stream_thinking):
            return ()

        return (
            kind(
                run_id=self._run_id,
                conversation_id=self._conversation_id,
                sequence=self.allocate_sequence(),
                content=content,
            ),
        )

    def _translate_native_call(self, part: NativeToolCallPart) -> tuple[AgentEvent, ...]:
        if not self._is_first_native(part):
            return ()

        return (
            ToolCallEvent(
                run_id=self._run_id,
                conversation_id=self._conversation_id,
                sequence=self.allocate_sequence(),
                tool_name=part.tool_name,
                arguments=part.args,
                tool_call_id=part.tool_call_id,
                native=True,
            ),
        )

    def _translate_native_result(self, part: NativeToolReturnPart) -> tuple[AgentEvent, ...]:
        if not self._is_first_native(part):
            return ()

        value = convert_native_tool_return_from_pydantic(part)
        return (
            ToolResultEvent(
                run_id=self._run_id,
                conversation_id=self._conversation_id,
                sequence=self.allocate_sequence(),
                tool_name=value.tool_name,
                content=value.content,
                tool_call_id=value.tool_call_id,
                outcome=value.outcome,
                metadata=value.metadata,
                native=True,
            ),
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

    def _translate_progress(self, event: OvidToolProgress | OvidCapabilityToolProgress) -> tuple[AgentEvent, ...]:
        if not (event.tool_call_id and event.tool_name):
            return ()

        return (
            ToolProgressEvent(
                run_id=self._run_id,
                conversation_id=self._conversation_id,
                sequence=self.allocate_sequence(),
                tool_call_id=event.tool_call_id,
                tool_name=event.tool_name,
                message=event.message,
                progress=event.progress,
                data=event.detail,
            ),
        )

    def _translate_tool_event(self, event: OvidToolEvent | OvidCapabilityToolEvent) -> CapabilityEvent:
        return CapabilityEvent(
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            sequence=self.allocate_sequence(),
            capability_id=event.owner_capability_id,
            event=event.event,
            payload=event.payload,
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
        )

    def translate_provider_retry(self, event: OvidProviderRetry) -> ProviderRetryEvent:
        return ProviderRetryEvent(
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            sequence=self.allocate_sequence(),
            attempt=event.attempt,
            delay_seconds=event.delay_seconds,
            failure_kind=event.failure_kind,
            cycle=event.cycle,
        )

    def _translate_capability_event(self, event: PydanticCapabilityEvent) -> CapabilityEvent:
        attribution = {'kind', 'capability_id', 'tool_call_id', 'tool_name', 'event_kind'}
        value = (
            event.data
            if isinstance(event, UnknownCapabilityEvent)
            else {field.name: getattr(event, field.name) for field in fields(event) if field.name not in attribution}
        )

        return CapabilityEvent(
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            sequence=self.allocate_sequence(),
            capability_id=event.capability_id,
            event=event.kind,
            payload=to_jsonable_python(value, bytes_mode='base64', fallback=lambda _: None),
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
        )
