import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls
from pytest_mock import MockerFixture

from ovid_core import InMemoryConversationStore, PersistenceError
from ovid_core.errors import TransportError
from ovid_core.journal import RunStartedEntry, StepCommittedEntry
from ovid_core.persistence import ConversationStore
from ovid_core.runtime import ConversationId, RunId
from ovid_core.server import AgentRegistration, AgentRunRequest, ServerConfig, StdioCancelRequest, create_ag_ui_app
from ovid_core.sessions import BaseSessionHook, RunEnd, SessionContext
from tests.server.server_helpers import allow, open_server_client
from tests.server.tree_helpers import CONTEXT, build_prompt_request, build_tree_runtime, load_entry_ids, run
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import DangerTool
from tests.support.journal_consumer import PlainHistoryStore, build_run_request
from tests.support.partial_consumer import (
    StdioStep,
    WaitingTool,
    build_registration,
    build_tool_call,
    get_failure,
    open_stdio_session,
)
from tests.support.session_consumer import build_prompt


class _EndHook(BaseSessionHook):
    """Record each end, and the outcomes that the store has at that time."""

    def __init__(self, store: InMemoryConversationStore | None = None) -> None:
        self.store = store
        self.ends: list[RunEnd] = []
        self.stored: list[str | None] = []
        self.contexts: list[SessionContext] = []

    @property
    def outcomes(self) -> list[str]:
        return [end.outcome for end in self.ends]

    async def handle_run_end(self, context: SessionContext, end: RunEnd) -> None:
        self.contexts.append(context)
        self.ends.append(end)
        if self.store is not None:
            runs = (await self.store.load_journal(context.conversation_id)).runs
            self.stored.extend(run.outcome for run in runs if run.run_id == end.run_id)


async def _build_registration(
    model: str, *hooks: BaseSessionHook, waiting: WaitingTool | None = None
) -> AgentRegistration[AgentDependencies, str]:
    """`model` is the text of the answer, the name of the tool that the model calls, or `fail`."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del messages, info
        if model == 'fail':
            raise ModelAPIError('partial', 'provider down')
        yield build_tool_call(model, 'c1') if model in ('wait', 'danger') else model

    registration = await build_registration(stream, (waiting or WaitingTool(), DangerTool()))
    return replace(registration, session_hooks=hooks)


async def _add_open_run(store: InMemoryConversationStore, conversation_id: ConversationId) -> RunId:
    """Leave the store as a process that stops during a run leaves it."""
    run_id = RunId.new()
    started = RunStartedEntry(run_id=run_id, at=datetime.now(UTC))
    step = StepCommittedEntry(run_id=run_id, messages=(build_prompt('Lost.'),))
    await store.append_entries(conversation_id, (started, step))

    return run_id


@pytest.mark.parametrize(
    ('model', 'outcome'),
    (('done', 'completed'), ('danger', 'deferred'), ('fail', 'failed'), ('wait', 'timeout'), ('wait', 'cancelled')),
)
async def test_each_stored_end_reaches_the_hook_one_time_after_the_store(model: str, outcome: str) -> None:
    store, waiting, conversation_id = InMemoryConversationStore(), WaitingTool(), ConversationId.new()
    hook = _EndHook(store)
    registration = await _build_registration(model, hook, waiting=waiting)
    cancel: tuple[StdioStep, ...] = (waiting.started, StdioCancelRequest(request_id='c', target_request_id='r1'))
    config = ServerConfig(run_timeout_seconds=0.3 if outcome == 'timeout' else 60)

    await open_stdio_session(
        registration,
        store,
        build_run_request('r1', AgentRunRequest(prompt='Start.', conversation_id=conversation_id)),
        *(cancel if outcome == 'cancelled' else ()),
        'r1',
        config=config,
    )

    [stored_run] = (await store.load_journal(conversation_id)).runs
    assert hook.ends == [RunEnd(run_id=stored_run.run_id, outcome=stored_run.outcome or 'lost')]
    assert (hook.outcomes, hook.stored) == ([outcome], [outcome])


async def test_a_run_that_a_stopped_process_left_open_ends_as_lost_before_the_next_run() -> None:
    store, conversation_id = InMemoryConversationStore(), ConversationId.new()
    lost = await _add_open_run(store, conversation_id)
    hook = _EndHook()
    runtime = build_tree_runtime(await _build_registration('done', hook), store)

    await run(runtime, build_prompt_request('Go on.', conversation_id))
    await run(runtime, build_prompt_request('Again.', conversation_id))

    assert (hook.ends[0].run_id, hook.outcomes) == (lost, ['lost', 'completed', 'completed'])


async def test_a_fork_that_closes_an_open_run_reports_it_with_the_history() -> None:
    store, conversation_id = InMemoryConversationStore(), ConversationId.new()
    lost = await _add_open_run(store, conversation_id)
    hook = _EndHook()
    runtime = build_tree_runtime(await _build_registration('done', hook), store)
    [entry] = await load_entry_ids(store, conversation_id)

    await runtime.trees.fork('writer', conversation_id, entry, CONTEXT)

    assert hook.ends == [RunEnd(run_id=lost, outcome='lost')]
    assert [message.parts for message in hook.contexts[0].messages] == [build_prompt('Lost.').parts]


async def test_a_commit_that_fails_reports_no_end(mocker: MockerFixture) -> None:
    store, hook = InMemoryConversationStore(), _EndHook()
    mocker.patch.object(store, 'commit', side_effect=PersistenceError('private store failure'))

    frames = await open_stdio_session(
        await _build_registration('fail', hook), store, build_run_request('r1', AgentRunRequest(prompt='Go.')), 'r1'
    )

    assert get_failure(frames, 'r1')[0] == [False]
    assert hook.ends == []


@pytest.mark.parametrize('store', (None, PlainHistoryStore()))
async def test_a_store_without_a_journal_reports_the_end_and_no_store_reports_nothing(
    store: ConversationStore | None,
) -> None:
    hook = _EndHook()
    runtime = build_tree_runtime(await _build_registration('done', hook), store)

    await run(runtime, build_prompt_request('Go.', ConversationId.new()))

    assert hook.outcomes == ([] if store is None else ['completed'])


class _SlowHook(BaseSessionHook):
    run_end_has_time_limit = False

    def __init__(self) -> None:
        self.started, self.release, self.ended = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def handle_run_end(self, context: SessionContext, end: RunEnd) -> None:
        self.started.set()
        await asyncio.sleep(0.05)
        await self.release.wait()
        self.ended.set()


class _LimitedHook(_SlowHook):
    run_end_has_time_limit = True


_SHORT_LIMIT = ServerConfig(session_hook_timeout_seconds=0.01, shutdown_grace_seconds=1)
_CANCEL = StdioCancelRequest(request_id='c', target_request_id='r1')


def _build_requests() -> tuple[StdioStep, StdioStep]:
    request = AgentRunRequest(prompt='Go.', conversation_id=ConversationId.new())
    return build_run_request('r1', request), build_run_request('r2', request)


async def test_a_completed_run_ends_after_a_hook_without_a_limit_and_keeps_the_conversation_busy() -> None:
    hook, request = _SlowHook(), build_prompt_request('Go.', ConversationId.new())
    runtime = build_tree_runtime(
        await _build_registration('done', hook), InMemoryConversationStore(), config=_SHORT_LIMIT
    )

    first = asyncio.create_task(run(runtime, request))
    await hook.started.wait()
    with pytest.raises(TransportError, match='already has an active run'):
        await run(runtime, request)
    hook.release.set()
    await first

    assert hook.ended.is_set()


@pytest.mark.parametrize(
    ('model', 'cancelled', 'code'),
    (('fail', None, 'provider_error'), ('wait', 'run', 'run_cancelled'), ('done', 'end', 'run_cancelled')),
)
async def test_a_hook_without_a_limit_outlives_a_stopped_run_and_keeps_the_conversation_busy(
    model: str, cancelled: str | None, code: str
) -> None:
    hook, waiting, (first, second) = _SlowHook(), WaitingTool(), _build_requests()
    registration = await _build_registration(model, hook, waiting=waiting)
    cancel = () if cancelled is None else ({'run': waiting.started, 'end': hook.started}[cancelled], _CANCEL)

    frames = await open_stdio_session(
        registration,
        InMemoryConversationStore(),
        *(first, *cancel, 'r1', second, 'r2', hook.release.set, hook.ended),
        config=_SHORT_LIMIT,
    )

    assert get_failure(frames, 'r1') == ([True], code)
    assert get_failure(frames, 'r2') == ([], 'conversation_busy')


async def test_another_slow_hook_stops_at_the_limit_and_the_conversation_continues() -> None:
    hook, (first, second) = _LimitedHook(), _build_requests()
    registration = await _build_registration('done', hook)

    frames = await open_stdio_session(
        registration, InMemoryConversationStore(), *(first, 'r1', second, 'r2'), config=_SHORT_LIMIT
    )

    assert [frame['request_id'] for frame in frames if frame['type'] == 'run_result'] == ['r1', 'r2']
    assert not hook.ended.is_set()


@pytest.mark.parametrize(('model', 'outcome'), (('done', 'completed'), ('fail', 'failed')))
async def test_ag_ui_reports_the_stored_end(model: str, outcome: str) -> None:
    hook = _EndHook()
    app = create_ag_ui_app(
        agents=(await _build_registration(model, hook),), authorize=allow, store=InMemoryConversationStore()
    )
    body = {
        'threadId': 'thread-1',
        'runId': 'client-run',
        'state': {},
        'messages': [{'id': 'user', 'role': 'user', 'content': 'Write.'}],
        'tools': [],
        'context': [],
        'forwardedProps': {},
    }

    async with open_server_client(app) as client:
        await client.post('/agents/writer', headers={'Authorization': 'Bearer allowed'}, json=body)

    assert hook.outcomes == [outcome]
