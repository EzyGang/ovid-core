import asyncio
from collections.abc import AsyncIterator

import pytest
from pydantic import JsonValue, TypeAdapter
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo

from ovid_core import AgentRunPolicy
from ovid_core.server import (
    AgentRunRequest,
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    ServerConfig,
    StdioCommandRequest,
    StdioRunRequest,
    create_stdio_server,
)
from tests.server.server_helpers import build_registration as build_command_registration
from tests.support.partial_consumer import build_registration, open_stdio_session


_FRAME_ADAPTER = TypeAdapter(dict[str, JsonValue])


async def _stream_slowly(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    del messages, info
    await asyncio.sleep(0.3)
    yield 'done'


async def _run_slowly(config: ServerConfig, policy: AgentRunPolicy) -> dict[str, JsonValue]:
    run = StdioRunRequest(request_id='r1', agent_id='writer', request=AgentRunRequest(prompt='Wait.'))
    registration = await build_registration(_stream_slowly, policy=policy)

    frames = await open_stdio_session(registration, None, run, 'r1', config=config)

    return frames[-1]


async def test_the_request_timeout_does_not_end_a_run() -> None:
    frame = await _run_slowly(ServerConfig(request_timeout_seconds=0.1), AgentRunPolicy())

    assert frame['type'] == 'run_result'


@pytest.mark.parametrize(('server_timeout', 'agent_timeout'), [(0.1, None), (None, 0.1), (60, 0.1), (0.1, 60)])
async def test_the_smaller_run_timeout_of_the_server_and_the_agent_ends_a_run(
    server_timeout: float | None, agent_timeout: float | None
) -> None:
    frame = await _run_slowly(
        ServerConfig(run_timeout_seconds=server_timeout), AgentRunPolicy(timeout_seconds=agent_timeout)
    )

    assert frame['error'] == {'code': 'timeout', 'message': 'Request timed out'}


async def test_command_without_server_deadline_completes() -> None:
    async def wait(_: RequestContext, __: AuthorizationResult, ___: JsonValue) -> JsonValue:
        await asyncio.sleep(0.01)
        return 'waited'

    async def authorize(_: RequestContext, __: str) -> AuthorizationResult:
        return AuthorizationResult(allowed=True)

    server = create_stdio_server(
        agents=(await build_command_registration(),),
        commands=(CommandRegistration(id='wait', description='Wait.', handler=wait),),
        authorize=authorize,
        config=ServerConfig(request_timeout_seconds=None),
    )
    request = f'{StdioCommandRequest(request_id="c1", command_id="wait").model_dump_json()}\n'.encode()
    incoming = iter((request,))
    done = asyncio.Event()
    frames: list[dict[str, JsonValue]] = []

    async def read(_: int) -> bytes:
        line = next(incoming, None)
        if line is not None:
            return line
        await done.wait()
        return b''

    async def write(payload: bytes) -> None:
        frames.append(_FRAME_ADAPTER.validate_json(payload))
        done.set()

    async with asyncio.timeout(5):
        await server._serve(reader=read, writer=write)

    assert frames == [{'version': 1, 'type': 'command_result', 'request_id': 'c1', 'result': 'waited'}]
