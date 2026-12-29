import asyncio
from collections.abc import AsyncIterator

import pytest
from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo

from ovid_core import AgentRunPolicy
from ovid_core.server import (
    AgentRunRequest,
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    ServerConfig,
    StdioRunRequest,
    allow_parent_process,
    create_stdio_server,
)
from ovid_core.testing import open_stdio_client
from tests.support.partial_consumer import build_registration, open_stdio_session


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

    server = create_stdio_server(
        agents=(),
        commands=(CommandRegistration(id='wait', description='Wait.', handler=wait),),
        authorize=allow_parent_process,
        config=ServerConfig(request_timeout_seconds=None),
    )

    async with open_stdio_client(server.run, timeout_seconds=5) as client:
        assert await client.run_command('wait') == 'waited'
