import asyncio
import json
from collections.abc import Callable
from typing import Any, Self

from pydantic_ai.messages import UserPromptPart
from pytest_mock import MockerFixture

from ovid_core.reports import ReportSource
from ovid_core.runtime import ConversationId
from ovid_core.server import (
    AgentRegistration,
    AgentRunRequest,
    AuthorizationResult,
    RequestContext,
    ServerEventHub,
    StdioRunRequest,
    create_stdio_server,
)
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    build_background_task_call,
    build_child_agent,
    build_task_call,
    create_background_runs,
    get_child_conversation_id,
    wait_for_event,
)
from tests.server.server_helpers import build_dependencies
from tests.support.journal_consumer import TranscriptStore


type _Frame = dict[str, Any]


async def _authorize(context: RequestContext, resource_id: str) -> AuthorizationResult:
    del context, resource_id
    return AuthorizationResult(allowed=True, principal='local')


class _Stdio:
    def __init__(self, parent: StepModel, child: ChildModel, *sources: ReportSource) -> None:
        self.parent, self.child, self.sources = parent, child, sources
        self.store = TranscriptStore()
        self.events = ServerEventHub()
        self.service = create_background_runs(self.store, events=self.events)
        self.conversation_id = ConversationId.new()
        self.frames: list[_Frame] = []
        self._lines: asyncio.Queue[bytes] = asyncio.Queue()
        self._changed = asyncio.Event()

    async def __aenter__(self) -> Self:
        agent = await build_child_agent(self.parent, self.child, self.store, background=self.service)
        registration = AgentRegistration(
            id='writer', description='Write.', agent=agent, dependencies=build_dependencies
        )
        server = create_stdio_server(
            agents=(registration,),
            authorize=_authorize,
            store=self.store,
            report_sources=(self.service, *self.sources),
            events=self.events,
        )
        self._serving = asyncio.create_task(server._serve(reader=self._read, writer=self._write))
        return self

    async def __aexit__(self, *_: object) -> None:
        self._lines.put_nowait(b'')
        await self._serving
        await self.service.aclose()

    async def _read(self, _: int) -> bytes:
        return await self._lines.get()

    async def _write(self, payload: bytes) -> None:
        self.frames.append(json.loads(payload))
        self._changed.set()

    def run(self, request_id: str, request: AgentRunRequest) -> None:
        frame = StdioRunRequest(request_id=request_id, agent_id='writer', request=request)
        self._lines.put_nowait(f'{frame.model_dump_json()}\n'.encode())

    def send_prompt(self, request_id: str) -> None:
        self.run(request_id, AgentRunRequest(prompt='Go.', conversation_id=self.conversation_id))

    def continue_pending(self, request_id: str) -> None:
        self.run(request_id, AgentRunRequest(continue_pending=True, conversation_id=self.conversation_id))

    async def wait_for_frame(self, match: Callable[[_Frame], bool]) -> _Frame:
        while not (found := [frame for frame in self.frames if match(frame)]):
            self._changed.clear()
            await self._changed.wait()
        return found[0]

    async def reply(self, request_id: str, kind: str) -> _Frame:
        return await self.wait_for_frame(lambda frame: (frame['request_id'], frame['type']) == (request_id, kind))


def _get_prompts(parent: StepModel) -> list[Any]:
    return [part.content for part in parent.requests[-1][-1].parts if isinstance(part, UserPromptPart)]


async def test_a_child_that_ends_during_the_parent_run_reaches_the_model_in_the_same_run() -> None:
    delivered = asyncio.Event()
    async with (
        asyncio.timeout(10),
        _Stdio(StepModel((build_background_task_call(),), delivered), ChildModel()) as stdio,
    ):
        finished = wait_for_event(stdio.events.subscribe(), 'child_run.finished')
        stdio.send_prompt('r1')
        await finished
        delivered.set()
        await stdio.reply('r1', 'run_result')

    [report] = _get_prompts(stdio.parent)
    assert report.startswith('Background task ')
    assert not [frame for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued']


async def test_a_child_that_ends_while_idle_queues_its_report_for_a_continue_pending_run() -> None:
    child = ChildModel(stall=True)
    async with asyncio.timeout(10), _Stdio(StepModel((build_background_task_call(),)), child) as stdio:
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        child.release.set()
        queued = await stdio.wait_for_frame(
            lambda frame: frame.get('event', {}).get('event') == 'child_run.report_queued'
        )
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')
        stdio.continue_pending('r3')
        empty = await stdio.reply('r3', 'error')

    [report] = _get_prompts(stdio.parent)
    assert (queued['request_id'], queued['event']['conversation_id']) == (None, str(stdio.conversation_id))
    assert report.startswith('Background task ') and report.endswith('child answer')
    assert empty['error']['code'] == 'nothing_pending'


async def test_two_reports_that_queue_close_together_emit_one_event_and_one_continue_pending_run_takes_both() -> None:
    child = ChildModel(holds=('a', 'b'))
    calls = [(build_task_call(prompt, call_id=prompt, background=True),) for prompt in 'ab']
    async with asyncio.timeout(10), _Stdio(StepModel(*calls), child) as stdio:
        a, b = (get_child_conversation_id(stdio.conversation_id, prompt) for prompt in 'ab')
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        child.holds['a'].set()
        await stdio.wait_for_frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.finished')
        child.holds['b'].set()
        await stdio.wait_for_frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.report_queued')
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')

    [report] = _get_prompts(stdio.parent)
    queued = [
        frame['event'] for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued'
    ]
    assert [event['payload'] for event in queued] == [{'child_conversation_id': str(b)}]
    assert report.startswith(f'Background task {a} (explore) ended:')
    assert f'\n\nBackground task {b} (explore) ended:' in report


async def test_a_group_cancelled_while_idle_leaves_one_note_for_the_next_prompt_and_starts_no_run() -> None:
    child = ChildModel(stall=True)
    calls = (build_background_task_call('b1'), build_background_task_call('b2'))
    async with asyncio.timeout(10), _Stdio(StepModel(calls), child) as stdio:
        first, second = (get_child_conversation_id(stdio.conversation_id, call_id) for call_id in ('b1', 'b2'))
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        await child.stalled.wait()
        await stdio.service.cancel_all(stdio.conversation_id)
        stdio.send_prompt('r2')
        await stdio.reply('r2', 'run_result')

    note = (
        f'2 background tasks started together have ended.\n\nBackground task {first} (explore) was cancelled.'
        f'\n\nBackground task {second} (explore) was cancelled.'
    )
    assert _get_prompts(stdio.parent) == [note, 'Go.']
    assert not [frame for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued']


async def test_a_child_cancelled_during_the_parent_run_reaches_the_model_with_follow_up() -> None:
    hold, child = asyncio.Event(), ChildModel(stall=True)
    async with asyncio.timeout(10), _Stdio(StepModel((build_background_task_call(),), hold), child) as stdio:
        child_id = get_child_conversation_id(stdio.conversation_id, 'b1')
        stdio.send_prompt('r1')
        await child.stalled.wait()
        await stdio.service.cancel(child_id)
        hold.set()
        await stdio.reply('r1', 'run_result')

    assert _get_prompts(stdio.parent) == [f'Background task {child_id} (explore) was cancelled.']
    assert not [frame for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued']


async def test_a_second_report_source_queues_a_report_for_a_continue_pending_run(mocker: MockerFixture) -> None:
    source = mocker.Mock()
    async with asyncio.timeout(10), _Stdio(StepModel(), ChildModel(), source) as stdio:
        stdio.send_prompt('r1')
        await stdio.reply('r1', 'run_result')
        [report] = source.bind_report.call_args.args
        assert await report(stdio.conversation_id, 'Job ended.') == 'queued'
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')

    assert _get_prompts(stdio.parent) == ['Job ended.']
