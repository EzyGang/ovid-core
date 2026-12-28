import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import cast

from pydantic import JsonValue, TypeAdapter

from ovid_core.messages.content import UserContent
from ovid_core.runtime.events import AgentEvent
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.event_hub import ApplicationEvent
from ovid_core.server.models import AgentRunRequest, AgentRunResponse, ServerErrorResponse
from ovid_core.server.stdio import _STREAMS
from ovid_core.server.stdio_models import (
    StdioCommandRequest,
    StdioCommandResultResponse,
    StdioErrorResponse,
    StdioEventResponse,
    StdioInitializedResponse,
    StdioInitializeRequest,
    StdioRequest,
    StdioResponse,
    StdioRunRequest,
    StdioRunResultResponse,
)
from ovid_core.tools.deferred import DeferredToolAnswer


_RESPONSE = TypeAdapter(StdioResponse)


class StdioRequestError(Exception):
    """The server answered a request with an error response."""

    def __init__(self, error: ServerErrorResponse) -> None:
        super().__init__(f'{error.code}: {error.message}')
        self.error = error


class StdioClient:
    """Send requests to one stdio server and keep each response in `responses`, in the order of their arrival.

    Several requests can wait at the same time.
    A wait raises `AssertionError` when the server ends without the response.
    """

    def __init__(self, send_line: Callable[[bytes], Awaitable[None]]) -> None:
        self.responses: list[StdioResponse] = []
        self._send_line = send_line
        self._request_count = 0
        self._changed = asyncio.Event()
        self._ended = False
        self._failure: BaseException | None = None

    @property
    def events(self) -> list[AgentEvent | ApplicationEvent]:
        return [response.event for response in self.responses if isinstance(response, StdioEventResponse)]

    @property
    def errors(self) -> list[ServerErrorResponse]:
        return [response.error for response in self.responses if isinstance(response, StdioErrorResponse)]

    async def initialize(self) -> StdioInitializedResponse:
        return await self._get_result(
            StdioInitializeRequest(request_id=self._create_request_id()), StdioInitializedResponse
        )

    async def run(
        self,
        agent_id: str,
        prompt: str | tuple[UserContent, ...] | None = None,
        *,
        conversation_id: ConversationId | None = None,
        answers: Mapping[str, DeferredToolAnswer] | None = None,
        resume: bool = False,
        continue_pending: bool = False,
    ) -> AgentRunResponse:
        """Run an agent, and return its result after the run ends. The arguments are fields of `AgentRunRequest`."""
        run = AgentRunRequest(
            prompt=prompt,
            conversation_id=conversation_id,
            answers=None if answers is None else dict(answers),
            resume=resume,
            continue_pending=continue_pending,
        )
        line = StdioRunRequest(request_id=self._create_request_id(), agent_id=agent_id, request=run)

        return (await self._get_result(line, StdioRunResultResponse)).result

    async def run_command(self, command_id: str, arguments: JsonValue = None) -> JsonValue:
        line = StdioCommandRequest(request_id=self._create_request_id(), command_id=command_id, arguments=arguments)

        return (await self._get_result(line, StdioCommandResultResponse)).result

    async def request(self, request: StdioRequest) -> StdioResponse:
        """Send the request, and return the response that ends it. The response can be an error response."""
        earlier = len(self.responses)
        await self.send(request)

        return await self.wait_for(
            lambda response: response.request_id == request.request_id and not isinstance(response, StdioEventResponse),
            after=earlier,
        )

    async def send(self, request: StdioRequest) -> None:
        """Send the request without a wait for its response."""
        await self._send_line(f'{request.model_dump_json()}\n'.encode())

    async def wait_for(self, match: Callable[[StdioResponse], bool], *, after: int = 0) -> StdioResponse:
        """Return the first response that matches. It can be a response that arrived before this call.

        `after` skips this number of responses, for example the ones that arrived before a request.
        """
        checked = after
        while True:
            for response in self.responses[checked:]:
                if match(response):
                    return response
            checked = len(self.responses)
            if self._ended:
                raise AssertionError('The server ended without the expected response') from self._failure
            await self._changed.wait()

    async def wait_for_event(self, name: str) -> AgentEvent | ApplicationEvent:
        """Return the first event with this `kind` or this `event` name. It can have arrived before this call."""
        response = await self.wait_for(
            lambda response: (
                isinstance(response, StdioEventResponse)
                and name in (response.event.kind, getattr(response.event, 'event', None))
            )
        )

        return cast(StdioEventResponse, response).event

    async def _get_result[Result](self, request: StdioRequest, result_type: type[Result]) -> Result:
        response = await self.request(request)
        if isinstance(response, result_type):
            return response

        raise StdioRequestError(cast(StdioErrorResponse, response).error)

    def _create_request_id(self) -> str:
        self._request_count += 1

        return f'request-{self._request_count}'

    def _receive(self, line: bytes) -> None:
        self.responses.append(_RESPONSE.validate_json(line))
        self._notify()

    def _end(self, server: asyncio.Task[None]) -> None:
        self._ended = True
        self._failure = None if server.cancelled() else server.exception()
        self._notify()

    def _notify(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()


@asynccontextmanager
async def open_stdio_client(
    serve: Callable[[], Awaitable[None]], *, timeout_seconds: float = 60
) -> AsyncGenerator[StdioClient]:
    """Run a stdio server in this process, and close its input at the end of the block.

    `serve` is the `run` method of a `StdioAgentServer`, or a function that builds such a server and awaits its `run`.
    An error of the server reaches the test. The server gets no real stdin and stdout.
    """
    lines: asyncio.Queue[bytes] = asyncio.Queue()
    client = StdioClient(lines.put)

    async def read(_limit: int) -> bytes:
        return await lines.get()

    async def write(line: bytes) -> None:
        client._receive(line)

    async def run_server() -> None:
        _STREAMS.set((read, write))
        await serve()

    server = asyncio.create_task(run_server())
    server.add_done_callback(client._end)
    try:
        async with asyncio.timeout(timeout_seconds):
            yield client
            lines.put_nowait(b'')
            await server
    finally:
        server.cancel()
        await asyncio.wait({server})


@asynccontextmanager
async def open_stdio_process(
    *command: str | Path,
    environment: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout_seconds: float = 60,
) -> AsyncGenerator[StdioClient]:
    """Start a stdio server as a child process, and close its input at the end of the block.

    Without `environment`, the process gets the environment of this process.
    The block raises `AssertionError` when the process does not end with the exit code 0.
    """
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env=environment,
        cwd=cwd,
        limit=2**30,  # The default of 64 KiB is less than one response with a long history.
    )
    stdin, stdout = cast(asyncio.StreamWriter, process.stdin), cast(asyncio.StreamReader, process.stdout)

    async def write(line: bytes) -> None:
        # After the end of the process, the wait for the response reports the reason.
        with suppress(ConnectionError):
            stdin.write(line)
            await stdin.drain()

    async def receive_lines() -> None:
        async for line in stdout:
            client._receive(line)

    client = StdioClient(write)
    receiving = asyncio.create_task(receive_lines())
    receiving.add_done_callback(client._end)
    try:
        async with asyncio.timeout(timeout_seconds):
            yield client
            stdin.close()
            await receiving
            if exit_code := await process.wait():
                raise AssertionError(f'The server ended with the exit code {exit_code}')
    finally:
        if process.returncode is None:
            process.kill()
        await process.wait()
        await asyncio.wait({receiving})
