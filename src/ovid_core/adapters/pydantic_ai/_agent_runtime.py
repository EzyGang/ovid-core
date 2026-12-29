import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import asynccontextmanager, contextmanager
from typing import Never, Unpack

from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.tools import DeferredToolRequests as PydanticDeferredToolRequests

from ovid_core.adapters.pydantic_ai._agent_errors import normalize_run_error
from ovid_core.adapters.pydantic_ai._agent_stream import PydanticAIStream
from ovid_core.adapters.pydantic_ai._provider_retry import ProviderRetryRelay
from ovid_core.adapters.pydantic_ai._run_input import RunInput
from ovid_core.adapters.pydantic_ai._usage_tracking import build_usage_limits
from ovid_core.adapters.pydantic_ai.results import convert_result_from_pydantic
from ovid_core.agent_runtime import AgentRuntime, AgentStream, RunOptions, StreamOptions
from ovid_core.compaction.models import CompactionResult
from ovid_core.errors import CompactionUnavailableError, CredentialError
from ovid_core.messages.content import UserContent
from ovid_core.messages.models import AgentMessage
from ovid_core.policy import AgentRunPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import DeferredRunResult, RunResult


class PydanticAIAgentRuntime[Deps, Output](AgentRuntime[Deps, Output]):
    def __init__(
        self,
        *,
        agent: Agent[Deps, Output],
        policy: AgentRunPolicy,
        stream_thinking: bool,
        compaction: Callable[[tuple[AgentMessage, ...], str | None], Awaitable[CompactionResult]] | None,
        redactor: SecretRedactor,
    ) -> None:
        self._agent = agent
        self._policy = policy
        self._stream_thinking = stream_thinking
        self._compaction = compaction
        self._redactor = redactor

    @property
    def upstream_agent(self) -> Agent[Deps, Output]:
        return self._agent

    @property
    def policy(self) -> AgentRunPolicy:
        return self._policy

    async def run(
        self, prompt: str | Sequence[UserContent] | None, **options: Unpack[RunOptions[Deps]]
    ) -> RunResult[Output] | DeferredRunResult:
        run = RunInput[Deps].create(prompt, StreamOptions[Deps](**options, journal=None, pending=None))
        with _log_run(run.run_id, run.conversation_id):
            try:
                async with asyncio.timeout(self._policy.timeout_seconds):
                    result = await self._agent.run(
                        run.prompt,
                        output_type=[self._agent.output_type, PydanticDeferredToolRequests],
                        deps=options['deps'],
                        message_history=run.history,
                        deferred_tool_results=run.results,
                        run_id=str(run.run_id),
                        conversation_id=str(run.conversation_id),
                        usage_limits=build_usage_limits(self._policy),
                        capabilities=run.capabilities,
                    )
                normalized = convert_result_from_pydantic(
                    result, approvals=run.approvals.approvals, transcript=run.transcript, redactor=self._redactor
                )
                await run.recorder.record(normalized.usage)
            except Exception as error:
                _raise_normalized(error)

        return normalized

    async def compact(self, messages: tuple[AgentMessage, ...], *, instructions: str | None) -> CompactionResult:
        if self._compaction is None:
            raise CompactionUnavailableError('this agent has no compaction capability')
        try:
            return await self._compaction(messages, instructions)
        except Exception as error:
            _raise_normalized(error)

    @asynccontextmanager
    async def stream(
        self, prompt: str | Sequence[UserContent] | None, **options: Unpack[StreamOptions[Deps]]
    ) -> AsyncGenerator[AgentStream[Output]]:
        run = RunInput[Deps].create(prompt, options)
        retries = ProviderRetryRelay[Deps]()
        stream: PydanticAIStream[Output] | None = None
        with capture_run_messages() as captured, _log_run(run.run_id, run.conversation_id):
            try:
                async with (
                    asyncio.timeout(self._policy.timeout_seconds),
                    self._agent.run_stream_events(
                        run.prompt,
                        output_type=[self._agent.output_type, PydanticDeferredToolRequests],
                        deps=options['deps'],
                        message_history=run.history,
                        deferred_tool_results=run.results,
                        run_id=str(run.run_id),
                        conversation_id=str(run.conversation_id),
                        usage_limits=build_usage_limits(self._policy),
                        capabilities=(*run.capabilities, retries),
                    ) as events,
                ):
                    stream = PydanticAIStream(
                        events=events,
                        run_id=run.run_id,
                        conversation_id=run.conversation_id,
                        approvals=run.approvals.approvals,
                        transcript=run.transcript,
                        steering=run.steering,
                        retries=retries.events,
                        stream_thinking=self._stream_thinking,
                        redactor=self._redactor,
                    )
                    yield stream
            except (Exception, asyncio.CancelledError) as error:
                normalized = error if isinstance(error, asyncio.CancelledError) else normalize_run_error(error)
                if stream is not None:
                    stream.record_failure(captured, normalized, run.recorder.usage)
                _raise_as(error, normalized)

        if stream is None or not stream.complete:
            return

        await run.recorder.record(stream.result.usage)


@contextmanager
def _log_run(run_id: RunId, conversation_id: ConversationId) -> Generator[None]:
    logger = logging.getLogger('ovid_core')
    logger.info('Agent run started: run_id=%s conversation_id=%s', run_id, conversation_id)
    try:
        yield
    except asyncio.CancelledError:
        logger.info('Agent run cancelled: run_id=%s conversation_id=%s', run_id, conversation_id)
        raise
    except BaseException as error:
        logger.warning(
            'Agent run failed: run_id=%s conversation_id=%s error_type=%s',
            run_id,
            conversation_id,
            type(error).__name__,
        )
        raise

    logger.info('Agent run ended: run_id=%s conversation_id=%s', run_id, conversation_id)


def _raise_normalized(error: Exception) -> Never:
    _raise_as(error, normalize_run_error(error))


def _raise_as(error: BaseException, normalized: BaseException) -> Never:
    if normalized is error:
        raise error
    if isinstance(normalized, CredentialError):
        raise normalized from None

    raise normalized from error
