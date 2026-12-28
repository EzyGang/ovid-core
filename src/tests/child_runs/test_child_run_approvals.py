import asyncio
from dataclasses import dataclass

import pytest
from pytest_mock import MockerFixture

from ovid_core import OvidAgent
from ovid_core.child_runs import ChildApproval, ChildRunFinished
from ovid_core.runtime import ConversationId, DeferredRunResult, RunResult
from ovid_core.tools import InterruptedRunResume, ToolCallApproved, ToolCallDenied
from tests.child_runs.child_helpers import (
    Call,
    ChildModel,
    build_child_agent,
    build_task_call,
    get_child_conversation_id,
    get_last_metadata,
    run_parent,
)
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import CheckTool, DangerTool, ExternalTool, ScriptedModel
from tests.support.journal_consumer import TranscriptStore


_TASK = build_task_call('Delete the value.')
_DANGER: Call = ('danger', {'value': 1}, 'c1')
_EXTERNAL: Call = ('external', {'value': 1}, 'c1')


@dataclass(frozen=True, slots=True)
class _Deferred:
    agent: OvidAgent[AgentDependencies, str]
    store: TranscriptStore
    tool: DangerTool
    conversation_id: ConversationId
    result: DeferredRunResult

    @property
    def child_id(self) -> ConversationId:
        return get_child_conversation_id(self.conversation_id)

    async def answer(self, answer: ToolCallApproved | ToolCallDenied) -> RunResult[str] | DeferredRunResult | None:
        resume = self.result.requests.resume({'p1': answer})
        run = await run_parent(self.agent, self.store, self.conversation_id, prompt=None, resume=resume)

        return run.result


async def _start_deferred_parent() -> _Deferred:
    store, tool = TranscriptStore(), DangerTool()
    child = ChildModel(_DANGER)
    agent = await build_child_agent(ScriptedModel(_TASK), child, store, child_tools=(tool,))
    conversation_id = ConversationId.new()
    run = await run_parent(agent, store, conversation_id)
    assert isinstance(run.result, DeferredRunResult)

    return _Deferred(agent=agent, store=store, tool=tool, conversation_id=conversation_id, result=run.result)


async def _load_outcomes(store: TranscriptStore, conversation_id: ConversationId) -> list[str | None]:
    return [run.outcome for run in (await store.load_journal(conversation_id)).runs]


async def test_child_approval_request_defers_the_parent_with_one_approval() -> None:
    deferred = await _start_deferred_parent()

    [call] = deferred.result.requests.calls
    assert (call.tool_call_id, call.tool_name, call.kind) == ('p1', 'task', 'approval')
    assert call.metadata == {
        'child_run': {
            'child_conversation_id': str(deferred.child_id),
            'summary': "Child run 'explore' asks to run: danger",
            'calls': [{'tool_name': 'danger', 'arguments': {'value': 1}, 'reason': 'Deletes values', 'metadata': None}],
        }
    }
    assert deferred.tool.calls == []
    assert (await deferred.store.load_deferred_requests(deferred.child_id)) is not None


async def test_child_approval_request_keeps_the_metadata_of_the_child_call() -> None:
    store = TranscriptStore()
    child = ChildModel(('check', {'value': 1}, 'c1'))
    agent = await build_child_agent(ScriptedModel(_TASK), child, store, child_tools=(CheckTool(),))

    run = await run_parent(agent, store, ConversationId.new())

    assert isinstance(run.result, DeferredRunResult)
    [task] = run.result.requests.calls
    assert task.metadata is not None
    approval = ChildApproval.model_validate(task.metadata['child_run'])
    assert [(call.tool_name, call.metadata) for call in approval.calls] == [('check', {'limit': 10})]


async def test_approving_the_parent_call_continues_the_same_child() -> None:
    deferred = await _start_deferred_parent()

    result = await deferred.answer(ToolCallApproved())

    assert isinstance(result, RunResult)
    assert deferred.tool.calls == [(1, True)]
    assert await _load_outcomes(deferred.store, deferred.child_id) == ['deferred', 'completed']
    assert (await deferred.store.load_deferred_requests(deferred.child_id)) is None


async def test_denying_the_parent_call_leaves_the_child_pending_until_a_resume() -> None:
    deferred = await _start_deferred_parent()
    store, child_id = deferred.store, deferred.child_id

    await deferred.answer(ToolCallDenied())
    assert (await store.load_deferred_requests(child_id)) is not None

    parent, child = ScriptedModel(build_task_call('Continue.', call_id='p2', resume=str(child_id))), ChildModel(_DANGER)
    agent = await build_child_agent(parent, child, store, child_tools=(deferred.tool,))
    await run_parent(agent, store, ConversationId.new())

    assert get_last_metadata(parent).child_conversation_id == child_id
    assert deferred.tool.calls == []
    assert await _load_outcomes(store, child_id) == ['deferred', 'completed']
    assert (await store.load_deferred_requests(child_id)) is None


async def test_child_external_call_fails_without_a_parent_deferral() -> None:
    store, tool = TranscriptStore(), ExternalTool()
    child = ChildModel(_EXTERNAL)
    agent = await build_child_agent(ScriptedModel(_TASK), child, store, child_tools=(tool,))

    run = await run_parent(agent, store, ConversationId.new())

    assert isinstance(run.result, RunResult)
    assert ChildRunFinished.model_validate(run.child_events[-1].payload).outcome == 'completed'
    assert tool.calls == [(1, False)]


async def test_lost_parent_call_closes_as_interrupted_and_a_resume_continues_the_child(mocker: MockerFixture) -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    agent = await build_child_agent(ScriptedModel(_TASK), child, store)
    conversation_id = ConversationId.new()
    child_id = get_child_conversation_id(conversation_id)
    lost = mocker.patch('ovid_core.runs.coordinator._start_commit', return_value=None)
    running = asyncio.create_task(run_parent(agent, store, conversation_id))
    await child.stalled.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    lost.stop()

    await run_parent(agent, store, conversation_id, prompt=None, resume=InterruptedRunResume())
    [call] = (await store.load_journal(conversation_id)).tool_calls
    assert call.outcome == 'interrupted'

    child.stall = False
    resume = build_task_call('Continue.', call_id='p2', resume=str(child_id))
    await run_parent(await build_child_agent(ScriptedModel(resume), child, store), store, ConversationId.new())

    assert await _load_outcomes(store, child_id) == ['lost', 'completed']
