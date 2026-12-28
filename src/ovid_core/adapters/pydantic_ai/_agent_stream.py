import asyncio
from collections import deque
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, cast

from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    PartStartEvent,
)
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent

from ovid_core.adapters.pydantic_ai._agent_errors import normalize_run_error
from ovid_core.adapters.pydantic_ai._events import OvidProviderRetry
from ovid_core.adapters.pydantic_ai._request_parts import (
    get_tool_content_from_pydantic,
    get_tool_metadata_from_pydantic,
)
from ovid_core.adapters.pydantic_ai._steering import SteeringCapability
from ovid_core.adapters.pydantic_ai._stream_events import StreamEventTranslator
from ovid_core.adapters.pydantic_ai.results import (
    RunTranscript,
    convert_partial_from_pydantic,
    convert_result_from_pydantic,
)
from ovid_core.agent_runtime import AgentStream
from ovid_core.errors import AgentRunError, OvidCoreError
from ovid_core.messages.content import UserContent
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.events import (
    AgentEvent,
    ModelRequestStartedEvent,
    ProviderRetryEvent,
    RunCompletedEvent,
    RunDeferredEvent,
    RunFailedEvent,
    RunStartedEvent,
    ToolCallEvent,
    ToolDeferredEvent,
    ToolResultEvent,
    UsageUpdateEvent,
)
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.redaction import redact_event
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult
from ovid_core.tools.models import ToolApproval
from ovid_core.usage.models import Usage


class PydanticAIStream[Output](AgentStream[Output]):
    def __init__(
        self,
        *,
        events: AsyncIterator[AgentStreamEvent | AgentRunResultEvent[Any]],
        run_id: RunId,
        conversation_id: ConversationId,
        approvals: Mapping[str, ToolApproval],
        transcript: RunTranscript,
        steering: SteeringCapability[Any],
        retries: asyncio.Queue[OvidProviderRetry],
        stream_thinking: bool,
        redactor: SecretRedactor,
    ) -> None:
        self._events = events
        self._retries = retries
        self._upstream: asyncio.Future[AgentStreamEvent | AgentRunResultEvent[Any]] | None = None
        self._run_id = run_id
        self._conversation_id = conversation_id
        self._approvals = approvals
        self._transcript = transcript
        self._steering = steering
        self._redactor = redactor
        self._pending: deque[AgentEvent] = deque(
            (RunStartedEvent(run_id=run_id, conversation_id=conversation_id, sequence=0),)
        )
        self._result: RunResult[Output] | DeferredRunResult | None = None
        self._error: OvidCoreError | None = None
        self._partial: PartialRunResult | None = None
        self._expect_request = True
        self._request_index = 0
        self._translator = StreamEventTranslator(
            run_id=run_id, conversation_id=conversation_id, stream_thinking=stream_thinking, redactor=redactor
        )

    @property
    def result(self) -> RunResult[Output] | DeferredRunResult:
        if self._result is None:
            raise AgentRunError('Agent stream has not completed')

        return self._result

    @property
    def complete(self) -> bool:
        return self._result is not None

    def get_partial(self) -> PartialRunResult | None:
        return self._partial

    def steer(self, content: str | Sequence[UserContent]) -> str:
        return self._steering.enqueue(content, 'asap')

    def follow_up(self, content: str | Sequence[UserContent]) -> str:
        return self._steering.enqueue(content, 'when_idle')

    def record_failure(self, captured: Sequence[ModelMessage], error: BaseException, usage: Usage) -> None:
        self._partial = convert_partial_from_pydantic(
            captured,
            error=error,
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            usage=usage,
            transcript=self._transcript,
        )

    def __aiter__(self) -> PydanticAIStream[Output]:
        return self

    async def __anext__(self) -> AgentEvent:
        if self._pending:
            return self._pending.popleft()
        if self._error is not None:
            raise self._error

        while True:
            try:
                received = await self._receive()
            except StopAsyncIteration:
                raise
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._error = normalize_run_error(error)
                self._pending.extend(self._build_failure_events(self._error))
                return self._pending.popleft()

            if isinstance(received, ProviderRetryEvent):
                return received
            self._pending.extend(redact_event(event, self._redactor) for event in self._translate(received))
            if self._pending:
                return self._pending.popleft()

    def _build_failure_events(self, error: OvidCoreError) -> tuple[AgentEvent, ...]:
        held = self._translator.flush_text()
        failure = RunFailedEvent(
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            sequence=self._translator.allocate_sequence(),
            error_type=type(error).__name__,
            message=str(error),
            code=error.code,
            retryable=error.code.retryable,
            details=error.details,
        )

        return (*held, redact_event(failure, self._redactor))

    async def _receive(self) -> AgentStreamEvent | AgentRunResultEvent[Any] | ProviderRetryEvent:
        """Keep the upstream read open between calls, because a cancelled read can lose the run result."""
        if self._upstream is None:
            self._upstream = asyncio.ensure_future(anext(self._events))
        retry = asyncio.ensure_future(self._retries.get())
        try:
            await asyncio.wait((self._upstream, retry), return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            self._upstream.cancel()
            raise
        finally:
            retry.cancel()
        if retry.done() and not retry.cancelled():
            return self._translator.translate_provider_retry(retry.result())
        upstream, self._upstream = self._upstream, None

        return upstream.result()

    def _translate(self, event: AgentStreamEvent | AgentRunResultEvent[Any]) -> tuple[AgentEvent, ...]:
        if isinstance(event, PartStartEvent):
            return self._build_part_start_events(event)
        if isinstance(event, FunctionToolCallEvent) and event.part.tool_name and event.part.tool_call_id:
            return (
                ToolCallEvent(
                    run_id=self._run_id,
                    conversation_id=self._conversation_id,
                    sequence=self._translator.allocate_sequence(),
                    tool_name=event.part.tool_name,
                    arguments=event.part.args,
                    tool_call_id=event.part.tool_call_id,
                ),
            )
        if isinstance(event, FunctionToolResultEvent):
            return self._build_tool_result_events(event)
        if isinstance(event, AgentRunResultEvent):
            return self._build_result_events(cast(AgentRunResult[Output], event.result))

        return self._translator.translate(event)

    def _build_part_start_events(self, event: PartStartEvent) -> tuple[AgentEvent, ...]:
        events = list(self._translator.flush_text())
        if self._expect_request:
            events.append(
                ModelRequestStartedEvent(
                    run_id=self._run_id,
                    conversation_id=self._conversation_id,
                    sequence=self._translator.allocate_sequence(),
                    request_index=self._request_index,
                )
            )
            self._request_index += 1
            self._expect_request = False
        events.extend(self._translator.translate_part_start(event.part))

        return tuple(events)

    def _build_tool_result_events(self, event: FunctionToolResultEvent) -> tuple[AgentEvent, ...]:
        self._expect_request = True
        if not (event.part.tool_name and event.part.tool_call_id):
            return ()

        return (
            ToolResultEvent(
                run_id=self._run_id,
                conversation_id=self._conversation_id,
                sequence=self._translator.allocate_sequence(),
                tool_name=event.part.tool_name,
                content=get_tool_content_from_pydantic(event.part)[0],
                tool_call_id=event.part.tool_call_id,
                outcome=event.part.outcome,
                metadata=get_tool_metadata_from_pydantic(event.part),
            ),
        )

    def _build_result_events(self, value: AgentRunResult[Output]) -> tuple[AgentEvent, ...]:
        result = convert_result_from_pydantic(
            value, approvals=self._approvals, transcript=self._transcript, redactor=self._redactor
        )
        self._result = result
        request_usage = next(
            (
                message.request_usage
                for message in reversed(result.history or result.messages)
                if message.role == 'response'
            ),
            None,
        )
        deferred = self._build_deferred_events(result) if isinstance(result, DeferredRunResult) else ()
        usage_update = UsageUpdateEvent(
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            sequence=self._translator.allocate_sequence(),
            usage=result.usage,
            request_usage=request_usage,
            is_final=True,
        )
        terminal_type = RunDeferredEvent if isinstance(result, DeferredRunResult) else RunCompletedEvent
        terminal = terminal_type(
            run_id=self._run_id,
            conversation_id=self._conversation_id,
            sequence=self._translator.allocate_sequence(),
            usage=result.usage,
        )

        return (*deferred, usage_update, terminal)

    def _build_deferred_events(self, result: DeferredRunResult) -> tuple[ToolDeferredEvent, ...]:
        return tuple(
            ToolDeferredEvent(
                run_id=self._run_id,
                conversation_id=self._conversation_id,
                sequence=self._translator.allocate_sequence(),
                tool_call_id=request.tool_call_id,
                tool_name=request.tool_name,
                arguments=request.arguments,
                deferral_kind=request.kind,
                reason=request.approval.reason if request.approval is not None else None,
                metadata=request.metadata,
            )
            for request in result.requests.calls
        )
