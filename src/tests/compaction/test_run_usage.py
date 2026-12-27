from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.usage import RequestUsage as PydanticRequestUsage

from ovid_core import AgentDefinition, AgentRunError, InMemoryConversationStore, OvidAgent
from ovid_core.capabilities import BaseCapability, HistoryProcessorCapability
from ovid_core.compaction import CompactionCapability
from ovid_core.messages import AgentMessage, UserPromptPart
from ovid_core.messages import TextPart as OvidTextPart
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, RunContext
from ovid_core.runtime.events import UsageUpdateEvent
from ovid_core.usage import RequestUsage, Usage, UsageTracker
from tests.child_runs.child_helpers import run_parent
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import SafeTool


_STEPS = 4


class _ToolModel:
    """Call a tool in each of four steps, then answer or fail. A request without tools gets a summary."""

    def __init__(self, *, fails: bool) -> None:
        self._fails = fails
        self._requests = 0

    def respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        usage = PydanticRequestUsage(input_tokens=10, output_tokens=5)
        if not info.function_tools:
            return ModelResponse(parts=[TextPart('Summary.')], usage=usage)

        self._requests += 1
        if self._requests <= _STEPS:
            return ModelResponse(parts=[ToolCallPart('safe', {'value': 1}, f'c{self._requests}')], usage=usage)
        if self._fails:
            raise RuntimeError('offline')
        return ModelResponse(parts=[TextPart('Done.')], usage=usage)

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        [part] = self.respond(messages, info).parts
        if isinstance(part, ToolCallPart):
            yield {0: DeltaToolCall(name='safe', json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id)}
        else:
            assert isinstance(part, TextPart)
            yield part.content


async def _summarize(
    ctx: RunContext[AgentDependencies], messages: tuple[AgentMessage, ...]
) -> tuple[AgentMessage, ...]:
    del ctx
    if len(messages) < 5:
        return messages
    return (AgentMessage(role='request', parts=(UserPromptPart(content='Summary.'),)), *messages[-2:])


async def _replace_first_response(
    ctx: RunContext[AgentDependencies], messages: tuple[AgentMessage, ...]
) -> tuple[AgentMessage, ...]:
    """Keep the number of responses, with a response that no model request of the run gave."""
    del ctx
    if len(messages) != 5:
        return messages
    summary = AgentMessage(
        role='response',
        parts=(OvidTextPart(content='Summary.'),),
        request_usage=RequestUsage(),
        timestamp=datetime.now(UTC),
    )
    return (messages[0], summary, *messages[-2:])


_CAPABILITIES: tuple[BaseCapability[AgentDependencies], ...] = (
    HistoryProcessorCapability(id='summary', processor=_summarize),
    HistoryProcessorCapability(id='replacement', processor=_replace_first_response),
    CompactionCapability(id='compaction', trigger_tokens=10, keep_messages=2),
)
_SHORTENS_HISTORY = pytest.mark.parametrize('capability', _CAPABILITIES, ids=lambda capability: capability.id)


async def _build_agent(
    *capabilities: BaseCapability[AgentDependencies], fails: bool = False
) -> OvidAgent[AgentDependencies, str]:
    model = _ToolModel(fails=fails)
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset((SafeTool(),)),),
        capabilities=capabilities,
    )

    return await create_agent_factory({'primary': FunctionModel(model.respond, stream_function=model.stream)}).build(
        definition
    )


def _get_counts(usage: Usage) -> tuple[int, int, int, int]:
    return usage.request_count, usage.tool_calls, usage.input_tokens, usage.output_tokens


@_SHORTENS_HISTORY
async def test_a_run_that_drops_its_own_responses_reports_the_usage_of_all_requests(
    capability: BaseCapability[AgentDependencies],
) -> None:
    tracker = UsageTracker()

    result = await (await _build_agent(capability)).run(
        'Go.', deps=AgentDependencies(prefix='p'), usage_tracker=tracker
    )

    assert result.output == 'Done.'
    assert sum(message.run_id == result.run_id and message.role == 'response' for message in result.messages) < 5
    assert _get_counts(result.usage) == (5, 4, 50, 25)
    assert tracker.usage == result.usage


@_SHORTENS_HISTORY
async def test_a_stream_that_drops_its_own_responses_reports_and_stores_the_complete_run(
    capability: BaseCapability[AgentDependencies],
) -> None:
    store, conversation_id = InMemoryConversationStore(), ConversationId.new()
    complete = await run_parent(await _build_agent(), InMemoryConversationStore(), ConversationId.new())

    run = await run_parent(await _build_agent(capability), store, conversation_id)

    assert run.result is not None and complete.result is not None
    *updates, final = [event for event in run.events if isinstance(event, UsageUpdateEvent)]
    assert _get_counts(run.result.usage) == _get_counts(complete.result.usage)
    assert (final.usage, final.request_usage) == (run.result.usage, run.result.history[-1].request_usage)
    assert [(event.usage.request_count, event.usage.tool_calls) for event in updates] == [
        (step + 1, step) for step in range(_STEPS + 1)
    ]
    assert _get_counts(updates[-1].usage) == _get_counts(final.usage)
    assert await store.load(conversation_id) == run.result.history


@_SHORTENS_HISTORY
async def test_a_failed_run_that_drops_its_own_responses_keeps_the_usage_and_the_shortened_history(
    capability: BaseCapability[AgentDependencies],
) -> None:
    agent = await _build_agent(capability, fails=True)

    with pytest.raises(AgentRunError):
        async with agent.stream('Go.', deps=AgentDependencies(prefix='p')) as stream:
            async for _ in stream:
                pass

    partial = stream.get_partial()
    assert partial is not None
    assert (partial.usage.request_count, partial.usage.tool_calls) == (4, 4)
    contents = [getattr(part, 'content', None) for message in partial.history for part in message.parts]
    assert contents.count('Go.') <= 1
    assert contents.count('Summary.') == (capability.id != 'compaction')
