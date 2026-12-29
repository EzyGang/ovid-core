"""Exchange raw lines with a stdio server. A test that needs only typed responses uses `ovid_core.testing`."""

import asyncio
from collections import defaultdict
from collections.abc import Callable

from pydantic import JsonValue, TypeAdapter

from ovid_core.models import BaseModel
from ovid_core.server import (
    StdioAgentServer,
    StdioCancelRequest,
    StdioCommandRequest,
    StdioInitializeRequest,
    StdioRunRequest,
)


type StdioFrame = dict[str, JsonValue]
type StdioLine = StdioInitializeRequest | StdioRunRequest | StdioCommandRequest | StdioCancelRequest
type StdioStep = StdioLine | bytes | asyncio.Event | str | Callable[[], None]

_FRAME_ADAPTER = TypeAdapter(StdioFrame)


def encode_request(request: StdioLine) -> bytes:
    return f'{request.model_dump_json()}\n'.encode()


async def feed_server(server: StdioAgentServer, *steps: StdioStep) -> list[StdioFrame]:
    """Feed the steps to the server, then close stdin. Return the frames as the server wrote them.

    A `bytes` step is a line as it is. An event step waits for the event.
    A string step waits for the terminal frame of that request. A callable step runs before the next step.
    """
    pending = iter(steps)
    terminal: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
    frames: list[StdioFrame] = []

    async def read(_: int) -> bytes:
        for step in pending:
            if isinstance(step, bytes):
                return step
            if isinstance(step, str):
                await terminal[step].wait()
            elif isinstance(step, asyncio.Event):
                await step.wait()
            elif isinstance(step, BaseModel):
                return encode_request(step)
            else:
                step()
        return b''

    async def write(payload: bytes) -> None:
        frame = _FRAME_ADAPTER.validate_json(payload)
        frames.append(frame)
        if frame['type'] in ('run_result', 'command_result', 'error'):
            terminal[str(frame['request_id'])].set()

    async with asyncio.timeout(5):
        await server._serve(reader=read, writer=write)

    return frames
