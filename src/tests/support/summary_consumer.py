import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime

from pydantic_ai import messages as upstream
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core import AgentDefinition, OvidAgent
from ovid_core.compaction import (
    AgentSummarizer,
    CompactionCapability,
    PreparedSummaries,
    SummaryAugmenter,
    SummaryRequest,
    serialize_conversation,
)
from ovid_core.messages import AgentMessage, TextPart, UserPromptPart
from ovid_core.policy import AgentRunPolicy, ProviderRetryPolicy
from ovid_core.routing import ModelRef
from ovid_core.usage import RequestUsage
from tests.support.agent_helpers import create_agent_factory


class SummaryModel:
    """Give one output for each summary, and wait for `release` before each one."""

    def __init__(self, *outputs: str | Exception, released: bool = True) -> None:
        self.outputs = list(outputs)
        self.prompts: list[str] = []
        self.cancelled = False
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        if released:
            self.release.set()

    async def __call__(self, messages: list[upstream.ModelMessage], info: AgentInfo) -> upstream.ModelResponse:
        del info
        self.prompts.extend(
            str(part.content) for part in messages[-1].parts if isinstance(part, upstream.UserPromptPart)
        )
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return upstream.ModelResponse(parts=[upstream.TextPart(output)])


class MainModel:
    """Record each request, and answer it or raise the next failure."""

    def __init__(self, *failures: Exception) -> None:
        self.failures = list(failures)
        self.requests: list[list[upstream.ModelMessage]] = []

    async def stream(self, messages: list[upstream.ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del info
        self.requests.append(messages)
        if self.failures:
            raise self.failures.pop(0)
        yield 'Done.'

    async def respond(self, messages: list[upstream.ModelMessage], info: AgentInfo) -> upstream.ModelResponse:
        return upstream.ModelResponse(parts=[upstream.TextPart(text) async for text in self.stream(messages, info)])


def build_summary_prompt(request: SummaryRequest) -> str:
    return f'{request.previous}|{request.instructions}|{serialize_conversation(request.messages)}'


async def build_compacting_agent(
    main: MainModel,
    summaries: SummaryModel,
    *,
    keep_recent_tokens: int = 100,
    trigger_tokens: int = 1_000,
    trigger_ratio: float | None = None,
    context_window: int = 1_200,
    automatic: bool = True,
    summary_augmenters: tuple[SummaryAugmenter, ...] = (),
    prepared: PreparedSummaries | None = None,
) -> OvidAgent[None, str]:
    factory = create_agent_factory(
        {
            'primary': FunctionModel(main.respond, stream_function=main.stream),
            'summary': FunctionModel(summaries),
        }
    )
    policy = AgentRunPolicy(provider_retry=ProviderRetryPolicy(max_attempts=1))
    summarizer = AgentSummarizer(
        agent=await factory.build(
            AgentDefinition[None, str](
                model=ModelRef(name='summary'), deps_type=type(None), output_type=str, policy=policy
            )
        ),
        build_prompt=build_summary_prompt,
        keep_recent_tokens=keep_recent_tokens,
        prepared=prepared,
    )
    compaction = CompactionCapability[None](
        id='compaction',
        summarizer=summarizer,
        automatic=automatic,
        trigger_tokens=trigger_tokens if trigger_ratio is None else None,
        trigger_ratio=trigger_ratio,
        context_window=context_window,
        summary_augmenters=summary_augmenters,
    )
    return await factory.build(
        AgentDefinition[None, str](
            model=ModelRef(name='primary'),
            deps_type=type(None),
            output_type=str,
            policy=policy,
            capabilities=(compaction,),
        )
    )


def build_exchanges(count: int, *, size: int = 184) -> tuple[AgentMessage, ...]:
    """Build one prompt and one answer for each exchange. With the default size, an exchange has about 100 tokens."""
    return tuple(
        message
        for index in range(count)
        for message in (
            AgentMessage(role='request', parts=(UserPromptPart(content=f'q{index:02d} {"x" * size}'),)),
            AgentMessage(
                role='response',
                parts=(TextPart(content=f'a{index:02d} {"y" * size}'),),
                request_usage=RequestUsage(),
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            ),
        )
    )
