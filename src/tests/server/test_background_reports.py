import asyncio
import json
from collections.abc import Callable
from typing import Any, Self

import pytest
from pydantic import ValidationError
from pydantic_ai.messages import UserPromptPart
from pytest_mock import MockerFixture

from ovid_core.agent_runtime import PendingContent
from ovid_core.errors import RunNotActiveError
from ovid_core.messages.content import ImageUrl, TextContent
from ovid_core.runtime import ConversationId
from ovid_core.server import (
    AgentRegistration,
    AgentRunRequest,
    AuthorizationResult,
    RequestContext,
    StdioRunRequest,
    create_stdio_server,
)
from ovid_core.server.active_runs import _ActiveRuns
from ovid_core.server.pending import _continued_prompt
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    background_runs,
    background_task,
    child_agent,
    child_conversation,
    next_event,
)
from tests.server.server_helpers import dependencies
from tests.support.journal_consumer import TranscriptStore


type _Frame = dict[str, Any]


async def _authorize(context: RequestContext, resource_id: str) -> AuthorizationResult:
    del context, resource_id
    return AuthorizationResult(allowed=True, principal='local')


class _Stdio:
    """Serve one stdio connection of a server with background children, and keep the frames that it wrote."""

    def __init__(self, parent: StepModel, child: ChildModel) -> None:
        self.parent, self.child = parent, child
        self.store = TranscriptStore()
        self.service = background_runs(self.store)
        self.conversation_id = ConversationId.new()
        self.frames: list[_Frame] = []
        self._lines: asyncio.Queue[bytes] = asyncio.Queue()
        self._changed = asyncio.Event()

    async def __aenter__(self) -> Self:
        agent = await child_agent(self.parent, self.child, self.store, background=self.service)
        registration = AgentRegistration(id='writer', description='Write.', agent=agent, dependencies=dependencies)
        server = create_stdio_server(
            agents=(registration,), authorize=_authorize, store=self.store, background=self.service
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

    def prompt(self, request_id: str) -> None:
        self.run(request_id, AgentRunRequest(prompt='Go.', conversation_id=self.conversation_id))

    def continue_pending(self, request_id: str) -> None:
        self.run(request_id, AgentRunRequest(continue_pending=True, conversation_id=self.conversation_id))

    async def frame(self, match: Callable[[_Frame], bool]) -> _Frame:
        while not (found := [frame for frame in self.frames if match(frame)]):
            self._changed.clear()
            await self._changed.wait()
        return found[0]

    async def reply(self, request_id: str, kind: str) -> _Frame:
        return await self.frame(lambda frame: (frame['request_id'], frame['type']) == (request_id, kind))


def _prompts(parent: StepModel) -> list[Any]:
    return [part.content for part in parent.requests[-1][-1].parts if isinstance(part, UserPromptPart)]


async def test_a_child_that_ends_during_the_parent_run_reaches_the_model_in_the_same_run() -> None:
    delivered = asyncio.Event()
    async with asyncio.timeout(10), _Stdio(StepModel((background_task(),), delivered), ChildModel()) as stdio:
        finished = next_event(stdio.service.subscribe(), 'child_run.finished')
        stdio.prompt('r1')
        await finished
        delivered.set()
        await stdio.reply('r1', 'run_result')

    [report] = _prompts(stdio.parent)
    assert report.startswith('Background task ')
    assert not [frame for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued']


async def test_a_child_that_ends_while_idle_queues_its_report_for_a_continue_pending_run() -> None:
    child = ChildModel(stall=True)
    async with asyncio.timeout(10), _Stdio(StepModel((background_task(),)), child) as stdio:
        stdio.prompt('r1')
        await stdio.reply('r1', 'run_result')
        child.release.set()
        queued = await stdio.frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.report_queued')
        stdio.continue_pending('r2')
        await stdio.reply('r2', 'run_result')
        stdio.continue_pending('r3')
        empty = await stdio.reply('r3', 'error')

    [report] = _prompts(stdio.parent)
    assert (queued['request_id'], queued['event']['conversation_id']) == (None, str(stdio.conversation_id))
    assert report.startswith('Background task ') and report.endswith('child answer')
    assert empty['error']['code'] == 'nothing_pending'


async def test_a_child_cancelled_while_idle_leaves_a_note_for_the_next_prompt_and_starts_no_run() -> None:
    child = ChildModel(stall=True)
    async with asyncio.timeout(10), _Stdio(StepModel((background_task(),)), child) as stdio:
        child_id = child_conversation(stdio.conversation_id, 'b1')
        stdio.prompt('r1')
        await stdio.reply('r1', 'run_result')
        await child.stalled.wait()
        await stdio.service.cancel(child_id)
        await stdio.frame(lambda frame: frame.get('event', {}).get('event') == 'child_run.finished')
        stdio.prompt('r2')
        await stdio.reply('r2', 'run_result')

    assert _prompts(stdio.parent) == [f'Background task {child_id} (explore) was cancelled.', 'Go.']
    assert not [frame for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued']


async def test_a_child_cancelled_during_the_parent_run_reaches_the_model_with_follow_up() -> None:
    hold, child = asyncio.Event(), ChildModel(stall=True)
    async with asyncio.timeout(10), _Stdio(StepModel((background_task(),), hold), child) as stdio:
        child_id = child_conversation(stdio.conversation_id, 'b1')
        stdio.prompt('r1')
        await child.stalled.wait()
        await stdio.service.cancel(child_id)
        hold.set()
        await stdio.reply('r1', 'run_result')

    assert _prompts(stdio.parent) == [f'Background task {child_id} (explore) was cancelled.']
    assert not [frame for frame in stdio.frames if frame.get('event', {}).get('event') == 'child_run.report_queued']


async def test_follow_up_of_a_conversation_queues_while_the_run_ends_and_drops_a_full_queue(
    mocker: MockerFixture,
) -> None:
    runs, conversation_id = _ActiveRuns(), ConversationId.new()
    async with runs.run('writer') as active:
        runs.admit(active, conversation_id)
        active.stream = mocker.Mock()
        active.stream.follow_up.side_effect = RunNotActiveError('Run is not active')
        deliveries = [await runs.follow_up_conversation(conversation_id, f'Report {index}.') for index in range(33)]

    assert deliveries == ['queued'] * 32 + ['dropped']


def test_continue_pending_takes_text_and_files_and_excludes_other_input() -> None:
    image = ImageUrl(url='https://example.com/a.png')
    conversation_id = ConversationId.new()

    assert _continued_prompt(PendingContent(('One.', 'Two.'))) == 'One.\n\nTwo.'
    assert _continued_prompt(PendingContent(('One.', (image,)))) == (TextContent(content='One.'), image)
    with pytest.raises(ValidationError, match='cannot carry a prompt, tool answers, or resume'):
        AgentRunRequest(continue_pending=True, prompt='Go.', conversation_id=conversation_id)
    with pytest.raises(ValidationError, match='continue_pending require a conversation ID'):
        AgentRunRequest(continue_pending=True)
