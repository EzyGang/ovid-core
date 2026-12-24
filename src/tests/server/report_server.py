import asyncio
import json
from collections.abc import Callable
from typing import Any, Self

from ovid_core.child_runs import ChildMessagesCapability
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
from tests.child_runs.child_helpers import ChildModel, StepModel, build_child_agent, create_background_runs
from tests.server.server_helpers import build_dependencies
from tests.support.agent_consumer import AgentDependencies
from tests.support.journal_consumer import TranscriptStore


type Frame = dict[str, Any]


async def _authorize(context: RequestContext, resource_id: str) -> AuthorizationResult:
    del context, resource_id
    return AuthorizationResult(allowed=True, principal='local')


class ReportServer:
    """A stdio server that delivers the reports and the messages of the background children to the parent agent."""

    def __init__(self, parent: StepModel, child: ChildModel | StepModel, *sources: ReportSource) -> None:
        self.parent, self.child, self.sources = parent, child, sources
        self.store = TranscriptStore()
        self.events = ServerEventHub()
        self.service = create_background_runs(self.store, events=self.events)
        self.conversation_id = ConversationId.new()
        self.frames: list[Frame] = []
        self._lines: asyncio.Queue[bytes] = asyncio.Queue()
        self._changed = asyncio.Event()

    @property
    def queued_reports(self) -> list[Frame]:
        return [frame['event'] for frame in self.frames if is_report_queued(frame)]

    async def __aenter__(self) -> Self:
        messages = ChildMessagesCapability[AgentDependencies](background=self.service)
        agent = await build_child_agent(
            self.parent, self.child, self.store, child_capabilities=(messages,), background=self.service
        )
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

    async def wait_for_frame(self, match: Callable[[Frame], bool]) -> Frame:
        while not (found := [frame for frame in self.frames if match(frame)]):
            self._changed.clear()
            await self._changed.wait()
        return found[0]

    async def reply(self, request_id: str, kind: str) -> Frame:
        return await self.wait_for_frame(lambda frame: (frame['request_id'], frame['type']) == (request_id, kind))


def is_report_queued(frame: Frame) -> bool:
    return frame.get('event', {}).get('event') == 'child_run.report_queued'
