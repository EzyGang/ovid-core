import asyncio

import pytest
from pydantic_ai.messages import CompactionPart, ModelMessage

from ovid_core import OvidAgent
from ovid_core.compaction import PreparedSummaries
from ovid_core.messages import AgentMessage, UserPromptPart
from ovid_core.runtime import ConversationId
from tests.support.summary_consumer import MainModel, SummaryModel, build_compacting_agent, build_exchanges


CONVERSATION = ConversationId.new()
TRIGGER = build_exchanges(21, size=1_984)
BAND = TRIGGER[:26]


async def _build_agent(
    main: MainModel, summaries: SummaryModel, prepared: PreparedSummaries | None
) -> OvidAgent[None, str]:
    return await build_compacting_agent(
        main, summaries, keep_recent_tokens=2_000, trigger_tokens=20_000, context_window=23_529, prepared=prepared
    )


async def _send(agent: OvidAgent[None, str], main: MainModel, messages: tuple[AgentMessage, ...]) -> list[ModelMessage]:
    await agent.run('Next.', deps=None, messages=messages, conversation_id=CONVERSATION)
    return main.requests[-1]


def _get_summary(messages: list[ModelMessage]) -> str | None:
    return next((part.content for part in messages[0].parts if isinstance(part, CompactionPart)), None)


async def test_a_pass_runs_in_the_background_and_its_summary_replaces_the_covered_messages() -> None:
    main, summaries, prepared = MainModel(), SummaryModel('Prepared.', released=False), PreparedSummaries()
    agent = await _build_agent(main, summaries, prepared)

    async with asyncio.timeout(20):
        assert len(await _send(agent, main, BAND)) == 27
        await summaries.started.wait()
        assert len(await _send(agent, main, TRIGGER[:28])) == 29
    summaries.release.set()
    sent = await _send(agent, main, TRIGGER)

    assert _get_summary(sent) == 'Prepared.'
    assert len(sent) > 16
    assert len(summaries.prompts) == 1


async def test_the_trigger_waits_for_the_running_pass_instead_of_a_second_summary() -> None:
    main, summaries, prepared = MainModel(), SummaryModel('Prepared.', released=False), PreparedSummaries()
    agent = await _build_agent(main, summaries, prepared)

    await _send(agent, main, BAND)
    await summaries.started.wait()
    trigger = asyncio.create_task(_send(agent, main, TRIGGER))
    await asyncio.sleep(0.05)
    assert not trigger.done()
    summaries.release.set()

    assert _get_summary(await trigger) == 'Prepared.'
    assert len(summaries.prompts) == 1


@pytest.mark.parametrize('prepared_output', ['y' * 80_000, RuntimeError('provider failed'), '   '])
async def test_a_summary_that_is_larger_or_failed_leaves_the_trigger_to_a_new_summary(
    prepared_output: str | Exception,
) -> None:
    main, summaries = MainModel(), SummaryModel(prepared_output, 'Inline.')
    agent = await _build_agent(main, summaries, PreparedSummaries())

    await _send(agent, main, BAND)
    sent = await _send(agent, main, TRIGGER)

    assert _get_summary(sent) == 'Inline.'
    assert len(summaries.prompts) == 2


async def test_a_changed_covered_message_makes_the_prepared_summary_stale() -> None:
    main, summaries = MainModel(), SummaryModel('Prepared.', 'Inline.')
    agent = await _build_agent(main, summaries, PreparedSummaries())
    changed = (AgentMessage(role='request', parts=(UserPromptPart(content='changed'),)), *TRIGGER[1:])

    await _send(agent, main, BAND)
    sent = await _send(agent, main, changed)

    assert _get_summary(sent) == 'Inline.'
    assert len(summaries.prompts) == 2


async def test_close_and_discard_cancel_the_running_pass() -> None:
    main, summaries, prepared = MainModel(), SummaryModel('Unused.', released=False), PreparedSummaries()
    agent = await _build_agent(main, summaries, prepared)

    await _send(agent, main, BAND)
    await summaries.started.wait()
    await prepared.discard_pass(ConversationId.new())
    assert not summaries.cancelled
    await prepared.aclose()

    assert summaries.cancelled
    assert not prepared.has_pass(CONVERSATION)


async def test_a_run_without_prepared_summaries_starts_no_pass() -> None:
    main, summaries = MainModel(), SummaryModel('Inline.')
    agent = await _build_agent(main, summaries, None)

    await _send(agent, main, BAND)
    assert summaries.prompts == []
    sent = await _send(agent, main, TRIGGER)

    assert _get_summary(sent) == 'Inline.'
    assert len(summaries.prompts) == 1
