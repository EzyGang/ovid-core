import pytest
from pytest_mock import MockerFixture

from ovid_core import AgentRunPolicy, AgentUsageLimits, InMemoryConversationStore
from ovid_core.child_runs import ChildProfile, ChildRunFinished, ChildRunStarted
from ovid_core.child_runs.tool import TaskTool
from ovid_core.runtime import ConversationId, RunResult, TextDeltaEvent
from tests.child_runs.child_helpers import (
    EVENTS,
    Call,
    ChildModel,
    build_child_agent,
    build_task_call,
    get_child_conversation_id,
    get_last_metadata,
    get_last_return,
    run_parent,
)
from tests.support.deferred_consumer import SafeTool, ScriptedModel
from tests.support.journal_consumer import TranscriptStore


_SAFE: Call = ('safe', {'value': 1}, 'c1')


async def test_child_runs_on_its_own_model_tools_and_history() -> None:
    store, tool = TranscriptStore(), SafeTool()
    parent, child = ScriptedModel(build_task_call()), ChildModel(_SAFE)
    agent = await build_child_agent(parent, child, store, child_tools=(tool,))
    conversation_id = ConversationId.new()

    run = await run_parent(agent, store, conversation_id)

    child_id = get_child_conversation_id(conversation_id)
    metadata = get_last_metadata(parent)
    assert isinstance(run.result, RunResult)
    assert tool.calls == [(1, False)]
    assert child.tools[0] == ['safe']
    assert get_last_return(parent).content == 'child answer'
    assert (metadata.child_conversation_id, metadata.profile, metadata.outcome) == (child_id, 'explore', 'completed')
    assert metadata.usage.request_count == 2
    assert [run.outcome for run in (await store.load_journal(child_id)).runs] == ['completed']
    assert len(await store.load(child_id)) == 4
    [call] = (await store.load_journal(conversation_id)).tool_calls
    assert (call.tool_name, call.effect.kind, call.effect.replay) == ('task', 'external', 'unsafe')


async def test_parent_stream_shows_child_lifecycle_and_tool_events_without_text() -> None:
    store = InMemoryConversationStore()
    agent = await build_child_agent(
        ScriptedModel(build_task_call()), ChildModel(_SAFE), store, child_tools=(SafeTool(),)
    )

    run = await run_parent(agent, store, ConversationId.new())

    [first, *forwarded, last] = run.child_events
    started = ChildRunStarted.model_validate(first.payload)
    finished = ChildRunFinished.model_validate(last.payload)
    kinds = {EVENTS.validate_python(event.payload).kind for event in forwarded}
    assert {event.tool_call_id for event in run.child_events} == {'p1'}
    assert [first.event, last.event] == ['child_run.started', 'child_run.finished']
    assert {event.event for event in forwarded} == {'child_run.event'}
    assert (started.depth, started.title, started.prompt) == (1, 'Read one file', 'Read the file.')
    assert (finished.outcome, finished.output) == ('completed', 'child answer')
    assert kinds == {'tool_call', 'tool_result', 'usage_update'}
    assert [event.content for event in run.events if isinstance(event, TextDeltaEvent)] == ['done']


@pytest.mark.parametrize('timeout_seconds', [1_800, None])
async def test_task_call_outlasts_the_default_tool_timeout(timeout_seconds: float | None) -> None:
    store, parent = InMemoryConversationStore(), ScriptedModel(build_task_call())
    policy = AgentRunPolicy(tool_timeout_seconds=0.01)
    child = ChildModel(pause=0.05)
    agent = await build_child_agent(parent, child, store, timeout_seconds=timeout_seconds, policy=policy)

    await run_parent(agent, store, ConversationId.new())

    assert (get_last_return(parent).content, get_last_metadata(parent).outcome) == ('child answer', 'completed')


@pytest.mark.parametrize(('timeouts', 'expected'), [((60, 1_800), 1_810), ((60, None), None)])
def test_the_task_tool_has_no_timeout_when_a_profile_has_none(
    mocker: MockerFixture, timeouts: tuple[float | None, ...], expected: float | None
) -> None:
    profiles = tuple(
        ChildProfile(
            name=str(timeout),
            description='Read files.',
            agent=mocker.Mock(),
            limits=AgentUsageLimits(),
            timeout_seconds=timeout,
        )
        for timeout in timeouts
    )

    tool = TaskTool(profiles=profiles, store_for=mocker.Mock(), max_running=1, background=None)

    assert tool.timeout_seconds == expected


async def test_child_timeout_returns_the_last_child_text() -> None:
    store, parent = InMemoryConversationStore(), ScriptedModel(build_task_call())
    agent = await build_child_agent(parent, ChildModel(stall=True), store, timeout_seconds=0.05)

    await run_parent(agent, store, ConversationId.new())

    assert (get_last_return(parent).content, get_last_metadata(parent).outcome) == ('child ', 'timeout')
