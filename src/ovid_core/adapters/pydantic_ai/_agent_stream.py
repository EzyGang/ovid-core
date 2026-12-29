import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

from pydantic_ai.messages import AgentStreamEvent, ModelMessage
from pydantic_ai.run import AgentRunResult, AgentRunResultEvent

from ovid_core.adapters.pydantic_ai._agent_errors import normalize_run_error
from ovid_core.adapters.pydantic_ai._events import OvidProviderRetry
from ovid_core.adapters.pydantic_ai._run_input import RunInput
from ovid_core.adapters.pydantic_ai._stream_events import StreamEventTranslator
from ovid_core.adapters.pydantic_ai.results import convert_partial_from_pydantic
from ovid_core.agent_runtime import AgentStream
from ovid_core.errors import AgentRunError, OvidCoreError
from ovid_core.messages.content import UserContent
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.events import AgentEvent, ProviderRetryEvent
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult


type UpstreamEvent = AgentStreamEvent | AgentRunResultEvent[Any]
type StreamInbox = asyncio.Queue[asyncio.Future[UpstreamEvent] | OvidProviderRetry]


class PydanticAIStream[Output](AgentStream[Output]):
    """Deliver the events of one run.

    `inbox` receives each upstream event and, apart from these, each provider retry at the time of its wait.
    """

    def __init__(
        self,
        *,
        events: AsyncIterator[UpstreamEvent],
        run: RunInput[Any],
        inbox: StreamInbox,
        stream_thinking: bool,
        redactor: SecretRedactor,
    ) -> None:
        self._events = events
        self._run = run
        self._inbox = inbox
        self._redactor = redactor
        self._upstream: asyncio.Future[UpstreamEvent] | None = None
        self._translator = StreamEventTranslator(
            run_id=run.run_id, conversation_id=run.conversation_id, stream_thinking=stream_thinking, redactor=redactor
        )
        self._pending: deque[AgentEvent] = deque((self._translator.build_run_started(),))
        self._result: RunResult[Output] | DeferredRunResult | None = None
        self._error: OvidCoreError | None = None
        self._partial: PartialRunResult | None = None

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
        return self._run.steering.enqueue(content, 'asap')

    def follow_up(self, content: str | Sequence[UserContent]) -> str:
        return self._run.steering.enqueue(content, 'when_idle')

    def record_failure(self, captured: Sequence[ModelMessage], error: BaseException) -> None:
        self._partial = convert_partial_from_pydantic(
            captured,
            error=error,
            run_id=self._run.run_id,
            conversation_id=self._run.conversation_id,
            usage=self._run.tracking.usage,
            transcript=self._run.transcript,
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
                self._pending.extend(self._translator.translate_error(self._error))
                return self._pending.popleft()

            if isinstance(received, ProviderRetryEvent):
                return received
            self._pending.extend(self._translate(received))
            if self._pending:
                return self._pending.popleft()

    async def _receive(self) -> UpstreamEvent | ProviderRetryEvent:
        """Keep the upstream read open between calls, because a cancelled read can lose the run result."""
        if self._upstream is None:
            self._upstream = asyncio.ensure_future(anext(self._events))
            self._upstream.add_done_callback(self._inbox.put_nowait)
        try:
            received = await self._inbox.get()
        except asyncio.CancelledError:
            self._upstream.cancel()
            raise
        if isinstance(received, OvidProviderRetry):
            return self._translator.translate_provider_retry(received)
        self._upstream = None

        return received.result()

    def _translate(self, event: UpstreamEvent) -> tuple[AgentEvent, ...]:
        if not isinstance(event, AgentRunResultEvent):
            return self._translator.translate(event)

        self._result = self._run.convert_result(cast(AgentRunResult[Output], event.result), redactor=self._redactor)
        return self._translator.translate_result(self._result)
