import pytest
from pydantic import JsonValue
from pytest_mock import MockerFixture

from ovid_core import InMemoryConversationStore, PersistenceError
from ovid_core.persistence import ConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRunRequest, StdioErrorResponse, StdioEventResponse, StdioRunRequest
from ovid_core.tools import (
    DeferredToolAnswer,
    DeferredToolRequest,
    DeferredToolRequests,
    ToolCallApproved,
    ToolCallFailed,
    ToolCallReturned,
)
from tests.support.deferred_consumer import (
    DangerTool,
    ExternalTool,
    RecordingTool,
    ScriptedModel,
    build_deferred_registration,
    get_tool_returns,
)
from tests.support.partial_consumer import AppendOnlyStore, find_unanswered_calls, open_stdio_session
from tests.support.stdio_frames import StdioFrame


_CONVERSATION_ID = ConversationId.new()


def _build_run_request(request_id: str, *, prompt: str | None = None, **answers: DeferredToolAnswer) -> StdioRunRequest:
    return StdioRunRequest(
        request_id=request_id,
        agent_id='writer',
        request=AgentRunRequest(prompt=prompt, answers=answers or None, conversation_id=_CONVERSATION_ID),
    )


async def _run_session(
    model: ScriptedModel,
    tools: tuple[RecordingTool, ...],
    store: ConversationStore | None,
    *requests: StdioRunRequest,
) -> dict[str, list[StdioFrame]]:
    registration = await build_deferred_registration(model, tools)
    frames = await open_stdio_session(registration, store, *requests, requests[-1].request_id)

    return {
        request.request_id: [frame for frame in frames if frame['request_id'] == request.request_id]
        for request in requests
    }


def _get_event_kinds(frames: list[StdioFrame]) -> list[str]:
    return [StdioEventResponse.model_validate(frame).event.kind for frame in frames if frame['type'] == 'event']


def _get_error_code(frames: list[dict[str, JsonValue]]) -> str:
    return StdioErrorResponse.model_validate(frames[-1]).error.code


async def test_stdio_resumes_deferred_run_on_same_conversation() -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'))
    danger = DangerTool()
    store = InMemoryConversationStore()

    frames = await _run_session(
        model,
        (danger,),
        store,
        _build_run_request('r1', prompt='Delete.'),
        _build_run_request('r2', c1=ToolCallApproved()),
    )

    deferred = frames['r1'][-1]['result']
    completed = frames['r2'][-1]['result']
    assert _get_event_kinds(frames['r1'])[-3:] == ['tool_deferred', 'usage_update', 'run_deferred']
    assert isinstance(deferred, dict)
    assert deferred['output'] is None
    assert deferred['requests'] == {
        'calls': [
            {
                'tool_call_id': 'c1',
                'tool_name': 'danger',
                'arguments': {'value': 1},
                'kind': 'approval',
                'approval': {'required': True, 'reason': 'Deletes values', 'metadata': {'risk': 'high'}},
                'metadata': None,
            }
        ]
    }
    assert isinstance(completed, dict)
    assert completed['output'] == 'done'
    assert 'requests' not in completed
    assert _get_event_kinds(frames['r2'])[-2:] == ['usage_update', 'run_completed']
    assert danger.calls == [(1, True)]
    assert get_tool_returns(await store.load(_CONVERSATION_ID))[0][:2] == ('c1', 'success')
    assert await store.load_deferred_requests(_CONVERSATION_ID) is None


@pytest.mark.parametrize(
    'answers',
    [
        {'c1': ToolCallApproved(), 'e1': ToolCallFailed(message='down'), 'x9': ToolCallApproved()},
        {'c1': ToolCallReturned(value='forged'), 'e1': ToolCallFailed(message='down')},
        {'c1': ToolCallApproved(), 'e1': ToolCallApproved()},
        {'c1': ToolCallApproved()},
    ],
    ids=['not-pending', 'approval-as-result', 'external-as-approval', 'partial'],
)
async def test_stdio_rejects_invalid_answers_before_model_call(answers: dict[str, DeferredToolAnswer]) -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'), ('external', {'value': 2}, 'e1'))
    danger = DangerTool()
    store = InMemoryConversationStore()

    frames = await _run_session(
        model,
        (danger, ExternalTool()),
        store,
        _build_run_request('r1', prompt='Go.'),
        _build_run_request('r2', **answers),
    )

    assert [frame['type'] for frame in frames['r2']] == ['error']
    assert _get_error_code(frames['r2']) == 'invalid_tool_answers'
    assert len(model.requests) == 1
    assert danger.calls == []
    assert await store.load_deferred_requests(_CONVERSATION_ID) is not None


@pytest.mark.parametrize(
    ('store', 'code'),
    [
        (InMemoryConversationStore(), 'invalid_tool_answers'),
        (AppendOnlyStore(), 'deferred_tools_unavailable'),
        (None, 'deferred_tools_unavailable'),
    ],
    ids=['no-record', 'store-without-protocol', 'no-store'],
)
async def test_stdio_resume_fails_closed_without_stored_record(store: ConversationStore | None, code: str) -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'))

    frames = await _run_session(model, (DangerTool(),), store, _build_run_request('r1', c1=ToolCallApproved()))

    assert _get_error_code(frames['r1']) == code
    assert model.requests == []


async def test_stdio_new_prompt_interrupts_pending_calls_and_clears_record() -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'))
    danger = DangerTool()
    store = InMemoryConversationStore()

    frames = await _run_session(
        model, (danger,), store, _build_run_request('r1', prompt='Delete.'), _build_run_request('r2', prompt='Stop.')
    )

    assert frames['r2'][-1]['type'] == 'run_result'
    assert get_tool_returns(await store.load(_CONVERSATION_ID))[0][:2] == ('c1', 'interrupted')
    assert await store.load_deferred_requests(_CONVERSATION_ID) is None
    assert danger.calls == []


async def test_stdio_lost_record_write_rejects_resume_and_accepts_new_prompt(mocker: MockerFixture) -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'))
    danger = DangerTool()
    store = InMemoryConversationStore()
    mocker.patch.object(store, 'save_deferred_requests', side_effect=PersistenceError('disk full'))

    frames = await _run_session(
        model,
        (danger,),
        store,
        _build_run_request('r1', prompt='Delete.'),
        _build_run_request('r2', c1=ToolCallApproved()),
        _build_run_request('r3', prompt='Stop.'),
    )

    assert frames['r1'][-1]['type'] == 'error'
    assert _get_error_code(frames['r2']) == 'invalid_tool_answers'
    assert frames['r3'][-1]['type'] == 'run_result'
    assert danger.calls == []


async def test_stdio_record_without_messages_rejects_resume_and_new_prompt_clears_it() -> None:
    model = ScriptedModel()
    store = InMemoryConversationStore()
    stale = DeferredToolRequests(
        calls=(DeferredToolRequest(tool_call_id='c1', tool_name='danger', arguments={'value': 1}, kind='approval'),)
    )
    await store.save_deferred_requests(_CONVERSATION_ID, stale)

    frames = await _run_session(
        model,
        (DangerTool(),),
        store,
        _build_run_request('r1', c1=ToolCallApproved()),
        _build_run_request('r2', prompt='Hi.'),
    )

    assert _get_error_code(frames['r1']) == 'invalid_tool_answers'
    assert frames['r2'][-1]['type'] == 'run_result'
    assert len(model.requests) == 1
    assert await store.load_deferred_requests(_CONVERSATION_ID) is None


@pytest.mark.parametrize(
    'store',
    [AppendOnlyStore(), InMemoryConversationStore()],
    ids=['append-only', 'in-memory'],
)
async def test_stdio_interrupted_calls_persist_for_every_store(
    store: AppendOnlyStore | InMemoryConversationStore,
) -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'))
    danger = DangerTool()

    frames = await _run_session(
        model,
        (danger,),
        store,
        _build_run_request('r1', prompt='Delete.'),
        _build_run_request('r2', prompt='Stop.'),
        _build_run_request('r3', prompt='Continue.'),
    )
    stored = await store.load(_CONVERSATION_ID)

    assert [frames[request_id][-1]['type'] for request_id in ('r1', 'r2', 'r3')] == ['run_result'] * 3
    assert find_unanswered_calls(model.requests[-1]) == set()
    assert [(call_id, outcome) for call_id, outcome, _ in get_tool_returns(stored)] == [('c1', 'interrupted')]
    assert danger.calls == []
