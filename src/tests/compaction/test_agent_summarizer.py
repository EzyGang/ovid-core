from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from pydantic_ai.exceptions import ModelContextWindowExceededError, ModelHTTPError
from pydantic_ai.messages import CompactionPart as PydanticCompactionPart
from pydantic_ai.models.test import TestModel
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition
from ovid_core.compaction import (
    AgentSummarizer,
    CompactionCapability,
    SummaryAgent,
    estimate_context_tokens,
    find_previous_summary,
)
from ovid_core.compaction.summarizing import find_cut_point
from ovid_core.errors import ContextWindowError, ProviderError, SummaryDeferredError
from ovid_core.messages import (
    AgentMessage,
    AppEntryPart,
    CompactionPart,
    OpaqueRequestPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, DeferredRunResult, RunId, RunResult
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.tools import DeferredToolRequest, DeferredToolRequests
from ovid_core.usage import RequestUsage, Usage
from tests.support.agent_helpers import create_agent_factory
from tests.support.summary_consumer import MainModel, SummaryModel, build_compacting_agent, build_exchanges


SUMMARY = CompactionPart(content='Old summary.')
RESPONSE = AgentMessage(
    role='response',
    parts=(TextPart(content='answer'),),
    request_usage=RequestUsage(input_tokens=1_000, output_tokens=100),
)
TRAILING = AgentMessage(role='request', parts=(UserPromptPart(content='x' * 400),))


async def test_manual_compaction_updates_the_previous_summary_and_keeps_the_recent_messages() -> None:
    summaries = SummaryModel('First summary.', ' Second summary.\n')
    entry = AgentMessage(role='request', parts=(AppEntryPart(entry_type='bookmark'),))
    system = AgentMessage(role='request', parts=(SystemPromptPart(content='Be brief.'),))
    history = (system, *build_exchanges(3), entry, *build_exchanges(1))
    agent = await build_compacting_agent(
        MainModel(), summaries, automatic=False, summary_augmenters=(lambda messages: f'{len(messages)} replaced',)
    )

    first = await agent.compact(history, instructions='Keep errors.')
    second = await agent.compact((*first.history, *build_exchanges(1)))

    assert first.compacted and second.compacted
    assert first.history[0] == entry
    assert first.history[1].parts == (system.parts[0], CompactionPart(content='First summary.\n\n8 replaced'))
    assert first.history[2:] == history[8:]
    assert first.tokens_after < first.tokens_before
    assert first.usage.request_count == 1
    assert second.history[1].parts == (system.parts[0], CompactionPart(content='Second summary.\n\n4 replaced'))
    assert summaries.prompts[0].startswith('None|Keep errors.|[System]: Be brief.\n\n[User]: q00 ')
    assert summaries.prompts[1].startswith('First summary.\n\n8 replaced|None|[User]: q00 ')
    assert summaries.prompts[1].count('First summary.') == 1


@pytest.mark.parametrize(('count', 'summary'), [(1, 'Unused.'), (4, '  ')])
async def test_manual_compaction_without_older_messages_or_summary_text_keeps_the_history(
    count: int, summary: str
) -> None:
    history = build_exchanges(count)
    agent = await build_compacting_agent(MainModel(), SummaryModel(summary))

    result = await agent.compact(history)

    assert not result.compacted
    assert result.history == history
    assert result.tokens_after == result.tokens_before
    assert result.usage == Usage()


async def test_manual_compaction_rejects_a_summary_agent_that_defers_tool_calls(mocker: MockerFixture) -> None:
    deferred = DeferredRunResult(
        messages=(),
        usage=Usage(),
        run_id=RunId.new(),
        conversation_id=ConversationId.new(),
        requests=DeferredToolRequests(
            calls=(DeferredToolRequest(tool_call_id='call-1', tool_name='read', arguments={}, kind='approval'),)
        ),
    )
    summarizer = AgentSummarizer(
        agent=cast(SummaryAgent, mocker.Mock(run=mocker.AsyncMock(return_value=deferred))),
        build_prompt=lambda request: 'Summarize.',
        keep_recent_tokens=1,
    )
    capability = CompactionCapability[None](id='compaction', summarizer=summarizer, trigger_tokens=1)
    agent = await create_agent_factory({'primary': TestModel()}).build(
        AgentDefinition[None, str](
            model=ModelRef(name='primary'), deps_type=type(None), output_type=str, capabilities=(capability,)
        )
    )

    with pytest.raises(SummaryDeferredError, match='summarizer deferred tool calls'):
        await agent.compact(build_exchanges(3))


@pytest.mark.parametrize('trigger_ratio', [None, 0.8])
async def test_a_run_above_the_trigger_sends_the_summary_and_reports_its_usage(trigger_ratio: float | None) -> None:
    main = MainModel()
    history = build_exchanges(11)
    agent = await build_compacting_agent(main, SummaryModel('Summary.'), trigger_ratio=trigger_ratio)

    async with agent.stream('Next.', deps=None, messages=history) as stream:
        events = [event async for event in stream if isinstance(event, CapabilityEvent)]
    result = stream.result

    assert isinstance(result, RunResult)
    assert [event.event for event in events] == ['compaction.started', 'compaction.completed']
    started, completed = (event.payload for event in events)
    assert isinstance(started, dict) and isinstance(completed, dict)
    assert started['messages'] == 23
    assert completed['tokens'] < 200 < 1_000 < started['tokens']
    assert isinstance(completed['usage'], dict)
    assert completed['usage']['request_count'] == 1
    assert result.usage.request_count == 1
    assert main.requests[0][0].parts[0] == PydanticCompactionPart('Summary.')
    assert find_previous_summary(result.history)[0] == 'Summary.'
    assert history[-1] in result.history
    assert history[-3] not in result.history


async def test_a_run_without_automatic_compaction_sends_the_history_even_when_the_provider_refuses_it() -> None:
    main = MainModel(ModelContextWindowExceededError('primary', 'too long'))
    summaries = SummaryModel()
    agent = await build_compacting_agent(main, summaries, automatic=False)

    with pytest.raises(ContextWindowError):
        await agent.run('Next.', deps=None, messages=build_exchanges(11))

    assert len(main.requests) == 1
    assert summaries.prompts == []


async def test_a_request_that_the_provider_refuses_as_too_large_is_compacted_and_sent_again() -> None:
    main = MainModel(ModelContextWindowExceededError('primary', 'too long'))
    agent = await build_compacting_agent(main, SummaryModel('Summary.'))

    result = await agent.run('Next.', deps=None, messages=build_exchanges(4))

    assert isinstance(result, RunResult)
    assert result.output == 'Done.'
    assert [len(messages) for messages in main.requests] == [9, 3]


@pytest.mark.parametrize('failure', [RuntimeError('broken'), ModelHTTPError(status_code=503, model_name='summary')])
async def test_a_failed_summary_keeps_the_history_that_the_window_can_hold(failure: Exception) -> None:
    main = MainModel()
    agent = await build_compacting_agent(main, SummaryModel(failure))

    async with agent.stream('Next.', deps=None, messages=build_exchanges(11)) as stream:
        payloads = [event.payload async for event in stream if isinstance(event, CapabilityEvent)]

    started, completed = payloads
    assert isinstance(started, dict) and isinstance(completed, dict)
    assert completed['tokens'] == started['tokens']
    assert len(main.requests[0]) == 23


async def test_a_failed_summary_fails_the_run_when_the_window_cannot_hold_the_history() -> None:
    main = MainModel()
    failure = ModelHTTPError(status_code=503, model_name='summary')
    agent = await build_compacting_agent(main, SummaryModel(failure))

    with pytest.raises(ProviderError, match='unavailable, status 503'):
        await agent.run('Next.', deps=None, messages=build_exchanges(13))

    assert main.requests == []


async def test_a_summary_also_replaces_an_earlier_compaction_of_the_provider() -> None:
    summaries = SummaryModel('Summary.')
    compacted = RESPONSE.model_copy(
        update={'parts': (CompactionPart(content='Provider.', provider_name='anthropic'), TextPart(content='a'))}
    )
    agent = await build_compacting_agent(MainModel(), summaries, keep_recent_tokens=1_000)
    history = (TRAILING, compacted, *build_exchanges(1))

    unchanged = await agent.compact(history)
    result = await agent.compact((*history, *build_exchanges(1, size=4_000)))

    assert not unchanged.compacted
    assert '[Provider summary]: Provider.' in summaries.prompts[0]
    assert find_previous_summary(result.history) == ('Summary.', 1)
    assert not any(part.kind == 'compaction' for message in result.history[1:] for part in message.parts)


def test_context_estimate_uses_reported_usage_and_trailing_messages() -> None:
    assert estimate_context_tokens((RESPONSE, TRAILING)) == 1_202
    assert estimate_context_tokens(()) == 0

    provider_summary = AgentMessage(
        role='response',
        parts=(CompactionPart(provider_name='openai', provider_details={'encrypted_content': 'opaque'}),),
        request_usage=RequestUsage(input_tokens=100_000, output_tokens=1_000),
    )
    assert estimate_context_tokens((provider_summary, TRAILING)) < 200

    written = datetime(2026, 1, 1, tzinfo=UTC)
    summary = AgentMessage(role='request', parts=(SUMMARY,), timestamp=written)
    kept = RESPONSE.model_copy(update={'timestamp': written - timedelta(seconds=1)})
    later = RESPONSE.model_copy(update={'timestamp': written + timedelta(seconds=1)})
    assert estimate_context_tokens((summary, kept, TRAILING)) < 200
    assert estimate_context_tokens((summary, kept, TRAILING, later, TRAILING)) == 1_202

    provider_summary = provider_summary.model_copy(update={'timestamp': written})
    assert estimate_context_tokens((provider_summary, kept, TRAILING)) < 200
    assert estimate_context_tokens((provider_summary, kept, TRAILING, later, TRAILING)) == 1_202


def test_previous_summary_is_found_next_to_a_merged_prompt_and_in_the_format_of_the_harness() -> None:
    harness = OpaqueRequestPart(part_kind='compaction', payload={'part_kind': 'compaction', 'content': 'Harness.'})

    def build(*parts: CompactionPart | OpaqueRequestPart | UserPromptPart | SystemPromptPart) -> AgentMessage:
        return AgentMessage(role='request', parts=parts)

    assert find_previous_summary(()) == (None, 0)
    assert find_previous_summary((TRAILING,)) == (None, 0)
    assert find_previous_summary((build(SystemPromptPart(content='s'), SUMMARY), TRAILING)) == ('Old summary.', 1)
    assert find_previous_summary((build(SUMMARY, UserPromptPart(content='next')), RESPONSE)) == ('Old summary.', 0)
    assert find_previous_summary((build(SUMMARY), RESPONSE, build(harness))) == ('Harness.', 3)


def test_cut_point_never_starts_at_a_tool_result() -> None:
    messages = (
        AgentMessage(role='request', parts=(UserPromptPart(content='old request'),)),
        AgentMessage(
            role='response',
            parts=(ToolCallPart(tool_name='read', arguments={'path': 'old.py'}, tool_call_id='call-1'),),
            request_usage=RequestUsage(input_tokens=100),
        ),
        AgentMessage(
            role='request',
            parts=(ToolReturnPart(tool_name='read', content='x' * 4_000, tool_call_id='call-1'),),
        ),
        AgentMessage(role='request', parts=(UserPromptPart(content='recent request'),)),
    )

    assert find_cut_point(messages, start=0, keep_recent_tokens=500) == 3
    assert find_cut_point(messages[2:3], start=0, keep_recent_tokens=1) == 0
    assert find_cut_point(messages[:1], start=0, keep_recent_tokens=10_000) == 0
