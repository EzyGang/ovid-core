import pytest
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentUsageLimits
from ovid_core.child_runs import (
    BackgroundChildError,
    BackgroundChildFinished,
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
from ovid_core.tools import ToolExecutionContext
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    background_runs,
    background_task,
    child_agent,
    child_conversation,
    next_event,
    run_parent,
    task,
    tool_results,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.agent_helpers import agent_factory
from tests.support.deferred_consumer import DangerTool, SafeTool, tool_returns
from tests.support.journal_consumer import TranscriptStore


@pytest.mark.parametrize(
    ('approved', 'calls', 'answer'),
    [(True, [(1, True), (2, True)], 'danger 1'), (False, [], 'The user denied this call.')],
)
async def test_background_deferral_waits_for_one_answer_for_the_whole_batch(
    approved: bool, calls: list[tuple[int, bool]], answer: str
) -> None:
    store, tool = TranscriptStore(), DangerTool()
    child = ChildModel(('danger', {'value': 1}, 'c1'), ('danger', {'value': 2}, 'c2'))
    service = background_runs(store)
    events = service.subscribe()
    agent = await child_agent(StepModel((background_task(),)), child, store, child_tools=(tool,), background=service)
    conversation_id = ConversationId.new()
    child_id = child_conversation(conversation_id, 'b1')

    await run_parent(agent, store, conversation_id)
    deferred = ChildApproval.model_validate((await next_event(events, 'child_run.deferred')).payload)
    restarted = background_runs(store)

    assert [call.arguments for call in deferred.calls] == [{'value': 1}, {'value': 2}]
    assert [record.state for record in await service.records(conversation_id)] == ['waiting_approval']
    assert [record.state for record in await restarted.records(conversation_id)] == ['waiting_approval']
    assert await service.collect(conversation_id, child_id) is None
    assert await restarted.collect(conversation_id, child_id) is None
    with pytest.raises(BackgroundChildError):
        service.answer(ConversationId.new(), approved=True)
    with pytest.raises(BackgroundChildError):
        await service.collect(conversation_id, ConversationId.new())

    service.answer(child_id, approved=approved)
    finished = BackgroundChildFinished.model_validate((await next_event(events, 'child_run.finished')).payload)

    assert finished.outcome == 'completed'
    assert tool.calls == calls
    assert tool_returns(await store.load(child_id))[0][2] == answer
    runs = (await store.load_journal(child_id)).runs
    assert (runs[0].outcome, runs[-1].outcome) == ('deferred', 'completed')


async def test_after_a_process_loss_status_shows_lost_and_a_resume_continues_the_child(mocker: MockerFixture) -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    service = background_runs(store)
    agent = await child_agent(StepModel((background_task(),)), child, store, background=service)
    conversation_id = ConversationId.new()
    child_id = child_conversation(conversation_id, 'b1')
    await run_parent(agent, store, conversation_id)
    await child.stalled.wait()
    lost = mocker.patch('ovid_core.runs.coordinator._start_commit', return_value=None)
    await service.cancel(child_id)
    lost.stop()

    restarted, child.stall = background_runs(store), False
    resume = task('Continue.', call_id='p2', resume=str(child_id))
    parent = StepModel((('task_status', {}, 's1'),), (resume,))
    await run_parent(await child_agent(parent, child, store, background=restarted), store, conversation_id)

    [status, resumed] = [tool_results(request) for request in parent.requests[1:3]]
    [record] = await restarted.records(conversation_id)
    collected = await restarted.collect(conversation_id, child_id)
    assert str(status['s1'].content).startswith(f'{child_id} explore lost, -, 0 tokens, 0 tool calls')
    assert resumed['p2'].content == 'child answer'
    assert [run.outcome for run in (await store.load_journal(child_id)).runs] == ['lost', 'completed']
    assert [record.state for record in await background_runs(store).records(conversation_id)] == ['completed']
    assert (record.state, record.prompt, record.started_at) == ('completed', 'Read the file.', None)
    assert collected is not None and collected.content == 'child answer'


async def test_background_limits_end_a_child_with_budget_and_refuse_the_next_start() -> None:
    store, child = TranscriptStore(), ChildModel(('safe', {'value': 1}, 'c1'))
    parent = StepModel((background_task(),), (), (background_task('b2'),))
    service = background_runs(store, background_limits=AgentUsageLimits(requests=1))
    events = service.subscribe()
    agent = await child_agent(parent, child, store, child_tools=(SafeTool(),), background=service)
    conversation_id = ConversationId.new()

    await run_parent(agent, store, conversation_id)
    finished = BackgroundChildFinished.model_validate((await next_event(events, 'child_run.finished')).payload)
    await run_parent(agent, store, conversation_id)

    refused = tool_results(parent.requests[-1])['b2']
    assert finished.outcome == 'budget'
    assert refused.outcome == 'failed'
    assert 'Background tasks of this conversation reached their limits' in str(refused.content)


async def test_a_timeout_ends_the_child_and_a_resume_of_an_active_child_fails() -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    conversation_id = ConversationId.new()
    child_id = child_conversation(conversation_id, 'b1')
    service = background_runs(store)
    events = service.subscribe()
    parent = StepModel((background_task(),), (task('More.', call_id='p2', resume=str(child_id)),))
    agent = await child_agent(parent, child, store, timeout_seconds=0.2, background=service)

    await run_parent(agent, store, conversation_id)
    finished = BackgroundChildFinished.model_validate((await next_event(events, 'child_run.finished')).payload)

    refused = tool_results(parent.requests[2])['p2']
    assert (refused.outcome, 'is still active' in str(refused.content)) == ('failed', True)
    assert (finished.outcome, finished.output) == ('timeout', 'child ')


async def test_a_child_run_gets_only_task_and_plain_task_has_no_background_argument() -> None:
    store = TranscriptStore()
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='child'), deps_type=AgentDependencies, output_type=str
    )
    agent = await agent_factory({'child': ChildModel().model()}).build(definition)
    profile = ChildProfile(name='explore', description='Read files.', agent=agent, limits=AgentUsageLimits())
    background = ChildRunCapability[AgentDependencies](
        profiles=(profile,), store_for=lambda _: store, max_depth=2, background=background_runs(store)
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
    assert tools == ['task', 'task_status', 'task_collect', 'task_cancel']
    assert 'background' not in plain_task.args_type.model_json_schema()['properties']
    assert len(background.contributions.instructions) == 2
