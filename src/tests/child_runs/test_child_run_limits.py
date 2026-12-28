import asyncio
import json
from collections.abc import AsyncIterator

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentUsageLimits, InMemoryConversationStore
from ovid_core.capabilities import RequestBudgetCapability
from ovid_core.child_runs import ChildProfile, ChildRunCapability
from ovid_core.errors import ContextWindowError, PersistenceError
from ovid_core.journal import ConversationJournal
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId
from tests.child_runs.child_helpers import (
    ChildModel,
    build_child_agent,
    build_task_call,
    get_child_conversation_id,
    get_last_metadata,
    get_last_return,
    run_parent,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import SafeTool, ScriptedModel
from tests.support.journal_consumer import TranscriptStore


class _WorkingModel(ChildModel):
    """Write text with the first tool call only, and call a tool until the request forbids tool calls."""

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        self.requests.append(messages)
        if (info.model_settings or {}).get('tool_choice') == 'none':
            yield 'Final report.'
            return
        if len(self.requests) == 1:
            yield 'Found two files.'
        yield {0: DeltaToolCall(name='safe', json_args=json.dumps({'value': 1}), tool_call_id=f'c{len(self.requests)}')}


@pytest.mark.parametrize(
    ('capabilities', 'outcome', 'content'),
    [
        ((), 'usage_limit', 'Aggregate request limit reached\n\nFound two files.'),
        ((RequestBudgetCapability[AgentDependencies](requests=3),), 'completed', 'Final report.'),
    ],
)
async def test_a_child_at_its_request_limit_returns_its_last_text_or_a_final_report(
    capabilities: tuple[RequestBudgetCapability[AgentDependencies], ...], outcome: str, content: str
) -> None:
    store, parent, child = InMemoryConversationStore(), ScriptedModel(build_task_call()), _WorkingModel()
    agent = await build_child_agent(
        parent,
        child,
        store,
        child_tools=(SafeTool(),),
        child_capabilities=capabilities,
        limits=AgentUsageLimits(requests=3),
    )

    await run_parent(agent, store, ConversationId.new())

    assert (get_last_metadata(parent).outcome, get_last_return(parent).content) == (outcome, content)
    assert len(child.requests) == 3


@pytest.mark.parametrize(
    ('error', 'outcome', 'content'),
    [
        (RuntimeError('private text'), 'failed', 'Agent run failed (RuntimeError)'),
        (
            ExceptionGroup('tools', [ExceptionGroup('files', [KeyError('private text')]), ValueError('second')]),
            'failed',
            'Agent run failed (KeyError)',
        ),
        (ExceptionGroup('tools', [PersistenceError('The store is closed')]), 'failed', 'The store is closed'),
        (ContextWindowError('The context window is full'), 'context_overflow', 'The context window is full'),
    ],
)
async def test_child_error_returns_its_journal_outcome_and_a_safe_cause(
    mocker: MockerFixture, error: Exception, outcome: str, content: str
) -> None:
    store, parent, child = InMemoryConversationStore(), ScriptedModel(build_task_call()), ChildModel()
    mocker.patch.object(child, 'stream', side_effect=error)
    agent = await build_child_agent(parent, child, store)

    await run_parent(agent, store, ConversationId.new())

    assert (get_last_metadata(parent).outcome, get_last_return(parent).content) == (outcome, content)


async def test_an_unknown_error_outside_the_child_agent_reports_only_its_type(mocker: MockerFixture) -> None:
    store, parent, conversation_id = InMemoryConversationStore(), ScriptedModel(build_task_call()), ConversationId.new()
    agent, load_journal = await build_child_agent(parent, ChildModel(), store), store.load_journal

    async def fail_for_the_child(target: ConversationId) -> ConversationJournal:
        if target != conversation_id:
            raise OSError('private text')
        return await load_journal(target)

    mocker.patch.object(store, 'load_journal', side_effect=fail_for_the_child)

    await run_parent(agent, store, conversation_id)

    assert get_last_return(parent).content == 'Agent run failed (OSError)'


async def test_cancelling_the_parent_cancels_the_child() -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    agent = await build_child_agent(ScriptedModel(build_task_call()), child, store)
    conversation_id = ConversationId.new()

    running = asyncio.create_task(run_parent(agent, store, conversation_id))
    await child.stalled.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    child_runs = (await store.load_journal(get_child_conversation_id(conversation_id))).runs
    assert [run.outcome for run in child_runs] == ['cancelled']
    assert [run.outcome for run in (await store.load_journal(conversation_id)).runs] == ['cancelled']


@pytest.mark.parametrize(('max_running', 'expected'), [(1, 1), (2, 2)])
async def test_max_running_caps_parallel_children(max_running: int, expected: int) -> None:
    store, child = InMemoryConversationStore(), ChildModel(pause=0.02)
    parent = ScriptedModel(build_task_call(), build_task_call('Read another file.', call_id='p2'))
    agent = await build_child_agent(parent, child, store, max_running=max_running)

    await run_parent(agent, store, ConversationId.new())

    assert child.max_running == expected


@pytest.mark.parametrize(('max_depth', 'tools'), [(1, []), (2, ['task'])])
async def test_child_at_max_depth_has_no_task_tool(max_depth: int, tools: list[str]) -> None:
    store, child = InMemoryConversationStore(), ChildModel()
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='inner'), deps_type=AgentDependencies, output_type=str
    )
    inner = await create_agent_factory({'inner': ScriptedModel().build_model()}).build(definition)
    profile = ChildProfile(name='inner', description='Inner.', agent=inner, limits=AgentUsageLimits())
    nested = ChildRunCapability[AgentDependencies](profiles=(profile,), store_for=lambda _: store, max_depth=max_depth)
    agent = await build_child_agent(ScriptedModel(build_task_call()), child, store, child_capabilities=(nested,))

    await run_parent(agent, store, ConversationId.new())

    assert child.tools == [tools]


@pytest.mark.parametrize(
    ('arguments', 'message'),
    [
        ({'profile': 'nope', 'prompt': 'Go.'}, "Unknown profile 'nope'. Use one of: explore"),
        ({'profile': 'explore', 'prompt': 'Go.', 'resume': 'not-a-uuid'}, "Unknown child conversation 'not-a-uuid'"),
        ({'profile': 'explore', 'prompt': 'Go.', 'resume': str(ConversationId.new())}, 'Unknown child conversation'),
    ],
)
async def test_invalid_task_arguments_ask_the_model_to_retry(arguments: dict[str, JsonValue], message: str) -> None:
    store, parent = InMemoryConversationStore(), ScriptedModel(('task', arguments, 'p1'))
    agent = await build_child_agent(parent, ChildModel(), store)

    await run_parent(agent, store, ConversationId.new())

    retry = get_last_return(parent)
    assert retry.outcome == 'retried'
    assert message in str(retry.content)
