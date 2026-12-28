import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import partial
from uuid import NAMESPACE_URL, uuid5

from ag_ui.core import (
    AssistantMessage,
    BaseEvent,
    DeveloperMessage,
    RunAgentInput,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from pydantic_ai import capture_run_messages
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import DeferredToolRequestsEvent
from pydantic_ai.run import AgentRunResult
from pydantic_ai.ui import NativeEvent
from pydantic_ai.ui.ag_ui import AGUIAdapter
from starlette.responses import StreamingResponse

from ovid_core.adapters.pydantic_ai._agent_errors import normalize_run_error
from ovid_core.adapters.pydantic_ai._agent_runtime import PydanticAIAgentRuntime, _raise_as
from ovid_core.adapters.pydantic_ai._usage_tracking import RunUsageRecorder, UsageTrackingCapability, build_usage_limits
from ovid_core.adapters.pydantic_ai.messages import convert_message_from_pydantic, convert_messages_to_pydantic
from ovid_core.adapters.pydantic_ai.results import (
    RunTranscript,
    convert_partial_from_pydantic,
    convert_result_from_pydantic,
)
from ovid_core.agent_runtime import OvidAgent
from ovid_core.errors import AgentRunError, ServerConstructionError
from ovid_core.messages.models import AgentMessage
from ovid_core.redaction import SecretRedactor, StreamRedactor
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult


type AGUINativeEvent = NativeEvent
type CompletionCallback[Output] = Callable[[RunResult[Output] | DeferredRunResult], Awaitable[None]]


class AGUIAuthorityError(ValueError):
    pass


class AGUIDeferredToolsError(AgentRunError):
    pass


class PydanticAIAGUIRun[Deps, Output]:
    def __init__(
        self,
        *,
        agent: OvidAgent[Deps, Output],
        agent_id: str,
        body: bytes,
        accept: str | None,
    ) -> None:
        runtime = agent._get_runtime_for_adapter()
        if not isinstance(runtime, PydanticAIAgentRuntime):
            raise ServerConstructionError('AG-UI requires a Pydantic AI agent runtime')

        run_input = _validate_run_input(AGUIAdapter.build_run_input(body))
        self.conversation_id = ConversationId(root=uuid5(NAMESPACE_URL, f'ovid-ag-ui:{agent_id}:{run_input.thread_id}'))
        self._runtime: PydanticAIAgentRuntime[Deps, Output] = runtime
        self._adapter = AGUIAdapter[Deps, Output](
            agent=runtime.upstream_agent,
            run_input=run_input,
            accept=accept,
            manage_system_prompt='server',
        )
        self._messages = tuple(convert_message_from_pydantic(message) for message in self._adapter.messages)
        self._recorder = RunUsageRecorder(tracker=None)
        self._partial: PartialRunResult | None = None
        self._redactor = agent.redactor

    def get_partial(self) -> PartialRunResult | None:
        return self._partial

    def build_streaming_response(self, events: AsyncIterator[BaseEvent]) -> StreamingResponse:
        return self._adapter.streaming_response(events)

    async def stream_native_events(
        self,
        *,
        deps: Deps,
        messages: tuple[AgentMessage, ...],
        conversation_id: ConversationId,
    ) -> AsyncIterator[NativeEvent]:
        capability = UsageTrackingCapability(tracker=None, recorder=self._recorder)
        run_id = RunId.new()
        events = self._adapter.run_stream_native(
            message_history=convert_messages_to_pydantic(messages),
            conversation_id=str(conversation_id),
            run_id=str(run_id),
            deps=deps,
            usage_limits=build_usage_limits(self._runtime.policy),
            capabilities=(capability,),
        )

        deferred = False
        with capture_run_messages() as captured:
            try:
                async for event in events:
                    deferred = deferred or isinstance(event, DeferredToolRequestsEvent)
                    yield event
            except (Exception, asyncio.CancelledError) as error:
                normalized = _normalize_bridge_error(error, deferred=deferred)
                self._partial = convert_partial_from_pydantic(
                    captured,
                    error=normalized,
                    run_id=run_id,
                    conversation_id=conversation_id,
                    usage=self._recorder.usage,
                    transcript=RunTranscript(),
                )
                _raise_as(error, normalized)

    async def stream(
        self,
        events: AsyncIterator[NativeEvent],
        *,
        on_complete: CompletionCallback[Output],
    ) -> AsyncIterator[BaseEvent]:
        complete = partial(self._complete, on_complete=on_complete)

        async for event in _redact_events(self._adapter.transform_stream(events, on_complete=complete), self._redactor):
            yield event

    async def _complete(
        self,
        result: AgentRunResult[Output],
        *,
        on_complete: CompletionCallback[Output],
    ) -> None:
        try:
            normalized = convert_result_from_pydantic(result)
            await self._recorder.record(normalized.usage)
            normalized = normalized.model_copy(update={'messages': (*self._messages, *normalized.messages)})
            await on_complete(normalized)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            raise AgentRunError('Agent run failed') from error


async def _redact_events(events: AsyncIterator[BaseEvent], redactor: SecretRedactor) -> AsyncIterator[BaseEvent]:
    """Two events with a `delta` can split a secret, and each other event ends the text."""
    text = StreamRedactor(redactor)
    last: BaseEvent | None = None
    async for event in events:
        delta = getattr(event, 'delta', None)
        if isinstance(delta, str):
            last = event
            if settled := text.feed(delta):
                yield event.model_copy(update={'delta': settled})
            continue

        if last is not None and (held := text.flush()):
            yield last.model_copy(update={'delta': held})
        texts = {name: value for name, value in event if name != 'type' and isinstance(value, str | list | dict)}
        yield event.model_copy(update={name: redactor.redact_json(value) for name, value in texts.items()})


def _normalize_bridge_error(error: Exception | asyncio.CancelledError, *, deferred: bool) -> BaseException:
    if isinstance(error, asyncio.CancelledError):
        return error
    if deferred and isinstance(error, UserError):
        return AGUIDeferredToolsError('The AG-UI bridge does not support deferred tool calls')

    return normalize_run_error(error)


def _validate_run_input(run_input: RunAgentInput) -> RunAgentInput:
    if (
        run_input.tools
        or run_input.context
        or run_input.resume
        or run_input.state not in (None, {})
        or run_input.forwarded_props not in (None, {})
    ):
        raise AGUIAuthorityError('Client-controlled AG-UI run state is not accepted')

    if any(
        isinstance(message, (SystemMessage, DeveloperMessage, ToolMessage))
        or (isinstance(message, AssistantMessage) and bool(message.tool_calls))
        or (isinstance(message, UserMessage) and not isinstance(message.content, str))
        for message in run_input.messages
    ):
        raise AGUIAuthorityError('Client-controlled AG-UI history is not accepted')

    if (
        not run_input.thread_id
        or not run_input.messages
        or not isinstance(run_input.messages[-1], UserMessage)
        or not run_input.messages[-1].content
    ):
        raise AGUIAuthorityError('AG-UI input must end with a non-empty user message')

    return run_input.model_copy(update={'messages': run_input.messages[-1:]})
