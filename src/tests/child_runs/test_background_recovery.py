import pytest
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentUsageLimits
from ovid_core.child_runs import (
    BackgroundChildError,
    BackgroundChildFinished,
    BackgroundChildRuns,
    BackgroundTaskArgs,
    ChildApproval,
    ChildProfile,
    ChildRunCapability,
)
from ovid_core.child_runs.run import child_depth
from ovid_core.errors import ToolExecutionError
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, RunId
from ovid_core.runtime.context import RunContext
from ovid_core.server import ServerEventHub
from ovid_core.tools import ToolExecutionContext
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    build_background_task_call,
    build_child_agent,
    build_task_call,
    create_background_runs,
    get_child_conversation_id,
    get_tool_results,
    run_parent,
    wait_for_event,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import DangerTool, SafeTool, get_tool_returns
from tests.support.journal_consumer import TranscriptStore
from tests.support.partial_consumer import AppendOnlyStore


@pytest.mark.parametrize(
    ('approved', 'calls', 'answer'),
    [(True, [(1, True), (2, True)], 'danger 1'), (False, [], 'The user denied this call.')],
)
async def test_background_deferral_waits_for_one_answer_for_the_whole_batch(
    approved: bool, calls: list[tuple[int, bool]], answer: str
) -> None:
    store, tool = TranscriptStore(), DangerTool()
    child = ChildModel(('danger', {'value': 1}, 'c1'), ('danger', {'value': 2}, 'c2'))
    hub = ServerEventHub()
    service = create_background_runs(store, events=hub)
    events = hub.subscribe()
    agent = await build_child_agent(
        StepModel((build_background_task_call(),)), child, store, child_tools=(tool,), background=service
    )
    conversation_id = ConversationId.new()
    child_id = get_child_conversation_id(conversation_id, 'b1')

    await run_parent(agent, store, conversation_id)
    deferred = ChildApproval.model_validate((await wait_for_event(events, 'child_run.deferred')).payload)
    restarted = create_background_runs(store)

    assert [call.arguments for call in deferred.calls] == [{'value': 1}, {'value': 2}]
    assert [record.state for record in await service.list_records(conversation_id)] == ['deferred']
    assert [record.state for record in await restarted.list_records(conversation_id)] == ['deferred']
    assert await service.collect(conversation_id, child_id) is None
    assert await restarted.collect(conversation_id, child_id) is None
    with pytest.raises(BackgroundChildError, match='does not wait for an answer'):
        service.answer(conversation_id, ConversationId.new(), approved=True)
    with pytest.raises(BackgroundChildError, match='Unknown background task'):
        service.answer(ConversationId.new(), child_id, approved=not approved)
    with pytest.raises(BackgroundChildError):
        await service.collect(conversation_id, ConversationId.new())

    service.answer(conversation_id, child_id, approved=approved)
    with pytest.raises(BackgroundChildError, match='does not wait for an answer'):
        service.answer(conversation_id, child_id, approved=not approved)
    finished = BackgroundChildFinished.model_validate((await wait_for_event(events, 'child_run.finished')).payload)

    assert finished.outcome == 'completed'
    assert tool.calls == calls
    assert get_tool_returns(await store.load(child_id))[0][2] == answer
    runs = (await store.load_journal(child_id)).runs
    assert (runs[0].outcome, runs[-1].outcome) == ('deferred', 'completed')


async def test_after_a_process_loss_status_shows_lost_and_a_resume_continues_the_child(mocker: MockerFixture) -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    service = create_background_runs(store)
    agent = await build_child_agent(StepModel((build_background_task_call(),)), child, store, background=service)
    conversation_id = ConversationId.new()
    child_id = get_child_conversation_id(conversation_id, 'b1')
    await run_parent(agent, store, conversation_id)
    await child.stalled.wait()
    lost = mocker.patch('ovid_core.runs.commits._start_commit', return_value=None)
    await service.cancel(conversation_id, child_id)
    lost.stop()

    restarted, child.stall = create_background_runs(store), False
    resume = build_task_call('Continue.', call_id='p2', resume=str(child_id))
    parent = StepModel((('task_status', {}, 's1'),), (resume,))
    await run_parent(await build_child_agent(parent, child, store, background=restarted), store, conversation_id)

    [status, resumed] = [get_tool_results(request) for request in parent.requests[1:3]]
    [record] = await restarted.list_records(conversation_id)
    collected = await restarted.collect(conversation_id, child_id)
    assert str(status['s1'].content).startswith(f'{child_id} explore lost, -, 0 tokens, 0 tool calls')
    assert resumed['p2'].content == 'child answer'
    assert [run.outcome for run in (await store.load_journal(child_id)).runs] == ['lost', 'completed']
    assert [record.state for record in await create_background_runs(store).list_records(conversation_id)] == [
        'completed'
    ]
    assert (record.state, record.title, record.prompt, record.started_at) == (
        'completed',
        'Read one file',
        'Read the file.',
        None,
    )
    assert collected is not None and collected.content == 'child answer'


async def test_background_limits_end_a_child_with_usage_limit_and_refuse_the_next_start() -> None:
    store, child = TranscriptStore(), ChildModel(('safe', {'value': 1}, 'c1'))
    parent = StepModel((build_background_task_call(),), (), (build_background_task_call('b2'),))
    hub = ServerEventHub()
    service = create_background_runs(store, events=hub, background_limits=AgentUsageLimits(requests=1))
    events = hub.subscribe()
    agent = await build_child_agent(parent, child, store, child_tools=(SafeTool(),), background=service)
    conversation_id = ConversationId.new()

    await run_parent(agent, store, conversation_id)
    finished = BackgroundChildFinished.model_validate((await wait_for_event(events, 'child_run.finished')).payload)
    await run_parent(agent, store, conversation_id)

    refused = get_tool_results(parent.requests[-1])['b2']
    assert finished.outcome == 'usage_limit'
    assert refused.outcome == 'failed'
    assert 'Background tasks of this conversation reached their limits' in str(refused.content)


async def test_a_timeout_ends_the_child_and_a_resume_of_an_active_child_fails() -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    conversation_id = ConversationId.new()
    child_id = get_child_conversation_id(conversation_id, 'b1')
    hub = ServerEventHub()
    service = create_background_runs(store, events=hub)
    events = hub.subscribe()
    parent = StepModel((build_background_task_call(),), (build_task_call('More.', call_id='p2', resume=str(child_id)),))
    agent = await build_child_agent(parent, child, store, timeout_seconds=0.2, background=service)

    await run_parent(agent, store, conversation_id)
    finished = BackgroundChildFinished.model_validate((await wait_for_event(events, 'child_run.finished')).payload)

    refused = get_tool_results(parent.requests[2])['p2']
    assert (refused.outcome, 'is still active' in str(refused.content)) == ('failed', True)
    assert (finished.outcome, finished.output) == ('timeout', 'child ')


async def test_a_child_run_gets_only_task_and_plain_task_has_no_background_argument() -> None:
    store = TranscriptStore()
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='child'), deps_type=AgentDependencies, output_type=str
    )
    agent = await create_agent_factory({'child': ChildModel().build_model()}).build(definition)
    profile = ChildProfile(name='explore', description='Read files.', agent=agent, limits=AgentUsageLimits())
    background = ChildRunCapability[AgentDependencies](
        profiles=(profile,), max_depth=2, background=create_background_runs(store)
    )
    plain = ChildRunCapability[AgentDependencies](profiles=(profile,), store_for=lambda _: store)
    context = RunContext(deps=AgentDependencies(prefix='p'), run_id=RunId.new(), conversation_id=ConversationId.new())
    [toolset], [plain_toolset] = background.contributions.toolsets, plain.contributions.toolsets
    arguments = BackgroundTaskArgs(profile='explore', prompt='Go.', background=True)

    token = child_depth.set(1)
    try:
        [nested] = await toolset.get_tools(context)
        with pytest.raises(ToolExecutionError, match='cannot start a background task'):
            await nested.execute(ToolExecutionContext(run=context, tool_call_id='b1'), arguments)
    finally:
        child_depth.reset(token)

    [plain_task] = await plain_toolset.get_tools(context)
    tools = [tool.id for tool in await toolset.get_tools(context)]
    assert tools == ['task', 'task_status', 'task_collect', 'task_cancel', 'relay_send']
    assert 'background' not in plain_task.args_type.model_json_schema()['properties']
    assert len(background.contributions.instructions) == 2


def test_children_need_a_store_that_can_keep_them(mocker: MockerFixture) -> None:
    with pytest.raises(ValueError, match='child runs need store_for or background'):
        ChildRunCapability[None](profiles=())
    with pytest.raises(ValueError, match='history_store is not a ChildRunStore'):
        BackgroundChildRuns(history_store=AppendOnlyStore(), events=ServerEventHub(), shutdown_grace_seconds=1)

    store_for = mocker.Mock()
    service = BackgroundChildRuns(
        history_store=AppendOnlyStore(), store_for=store_for, events=ServerEventHub(), shutdown_grace_seconds=1
    )
    assert service.store_for is store_for
