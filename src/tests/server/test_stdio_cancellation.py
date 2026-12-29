import asyncio
import json
from collections.abc import AsyncIterator
from functools import partial
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo
from pytest_mock import MockerFixture

from ovid_core.messages.models import AgentMessage
from ovid_core.runtime import ConversationId, RunId
from ovid_core.server import (
    AgentRunRequest,
    AuthorizationResult,
    ServerConfig,
    StdioCancelRequest,
    StdioErrorResponse,
    StdioInitializeRequest,
    StdioRunRequest,
    allow_parent_process,
    create_stdio_server,
)
from ovid_core.server.active_runs import _ConnectionOwner
from ovid_core.server.stdio_connection import _StdioConnection
from ovid_core.testing import open_stdio_client
from tests.server.server_helpers import build_registration
from tests.support.stdio_frames import encode_request, feed_server


@pytest.mark.parametrize('persistence,termination', [(False, b''), (False, b'x' * 501), (True, b'')])
async def test_stdio_input_termination_cancels_before_shutdown(
    mocker: MockerFixture,
    persistence: bool,
    termination: bytes,
) -> None:
    blocked = asyncio.Event()
    lifecycle: list[str] = []

    async def wait() -> None:
        blocked.set()
        try:
            await asyncio.Event().wait()
        finally:
            lifecycle.append('cancelled')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        yield 'Hello'
        if not persistence:
            await wait()
        yield ' server'

    async def append(conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None:
        del conversation_id, messages
        await wait()

    async def shutdown() -> None:
        lifecycle.append('shutdown')

    mocker.patch('tests.server.server_helpers.stream_text', new=stream)
    registration = await build_registration()
    store = mocker.Mock()
    store.load = mocker.AsyncMock(return_value=())
    store.append = mocker.AsyncMock(side_effect=append)
    server = create_stdio_server(
        agents=(registration,),
        authorize=allow_parent_process,
        store=store if persistence else None,
        shutdown=shutdown,
        config=ServerConfig(max_body_bytes=500),
    )
    request = StdioRunRequest(request_id='run', agent_id='writer', request=AgentRunRequest(prompt='Wait.'))

    frames = await feed_server(server, request, blocked, termination)

    assert lifecycle == ['cancelled', 'shutdown']
    events = [frame['event']['kind'] for frame in frames if frame['type'] == 'event']
    assert events.count('run_failed') == 1
    assert 'run_completed' not in events
    assert not any(frame['type'] == 'run_result' for frame in frames)
    assert frames[-1]['error']['code'] == 'run_cancelled'


async def test_stdio_cancel_failure_is_correlated_and_does_not_break_later_frames(mocker: MockerFixture) -> None:
    blocked = asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        yield 'Hello'
        blocked.set()
        await asyncio.Event().wait()

    mocker.patch('tests.server.server_helpers.stream_text', new=stream)
    registration = await build_registration()
    server = create_stdio_server(agents=(registration,), authorize=allow_parent_process)
    cancel = server._runtime.cancel_owned
    attempts = 0

    async def fail_once(run_id: RunId, owner: _ConnectionOwner) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError('private cancellation failure')
        await cancel(run_id, owner)

    mocker.patch.object(server._runtime, 'cancel_owned', side_effect=fail_once)
    run = StdioRunRequest(request_id='run', agent_id='writer', request=AgentRunRequest(prompt='Wait.'))

    async with open_stdio_client(server.run, timeout_seconds=3) as client:
        await client.send(run)
        await blocked.wait()
        failed = await client.request(StdioCancelRequest(request_id='failed-cancel', target_request_id='run'))
        probe = await client.request(StdioInitializeRequest(request_id='probe'))
        await client.send(StdioCancelRequest(request_id='cancel', target_request_id='run'))
        cancelled = await client.wait_for(
            lambda response: response.request_id == 'run' and response.type in ('error', 'run_result')
        )

    assert isinstance(failed, StdioErrorResponse)
    assert failed.error.code == 'internal_error'
    assert 'private cancellation failure' not in failed.model_dump_json()
    assert probe.type == 'initialized'
    assert isinstance(cancelled, StdioErrorResponse)
    assert cancelled.error.code == 'run_cancelled'


async def test_run_scheduling_failure_releases_queue_and_completed_request_id(mocker: MockerFixture) -> None:
    frames: list[dict[str, Any]] = []

    async def write(payload: bytes) -> None:
        frames.append(json.loads(payload))

    authorize = mocker.AsyncMock(return_value=AuthorizationResult(allowed=True))
    server = create_stdio_server(agents=(), authorize=authorize)
    tasks = asyncio.TaskGroup()
    connection = _StdioConnection(
        agents=(),
        commands={},
        builtins={},
        authorize=authorize,
        config=ServerConfig(),
        runtime=server._runtime,
        writer=write,
        tasks=tasks,
    )
    request = encode_request(
        StdioRunRequest(
            request_id='run',
            agent_id='missing',
            request=AgentRunRequest(prompt='Run.'),
        )
    )
    async with asyncio.timeout(1):
        await connection.receive(request)
        await server._runtime.close()
        loop = asyncio.get_running_loop()
        mocker.patch.object(loop, 'create_task', side_effect=partial(loop.create_task, eager_start=True))
        async with tasks:
            await connection.receive(request)
            await connection.receive(request)
        await server._runtime.close()

    assert [frame['request_id'] for frame in frames] == ['run', 'run', 'run']
    assert [frame['error']['code'] for frame in frames] == [
        'internal_error',
        'agent_not_found',
        'agent_not_found',
    ]
