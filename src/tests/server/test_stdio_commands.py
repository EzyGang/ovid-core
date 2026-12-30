import asyncio
from collections.abc import AsyncIterator

from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo

from ovid_core.errors import AgentRunInputError
from ovid_core.server import (
    AgentRunRequest,
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    ServerConfig,
    StdioCommandRequest,
    StdioRunRequest,
)
from tests.support.partial_consumer import build_registration, open_stdio_session


async def test_concurrent_commands_run_beside_other_requests_and_normal_commands_wait() -> None:
    run_release, stuck_release = asyncio.Event(), asyncio.Event()

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        await run_release.wait()
        yield 'done'

    async def answer(_: RequestContext, __: AuthorizationResult, arguments: JsonValue) -> JsonValue:
        return arguments

    async def fail(_: RequestContext, __: AuthorizationResult, ___: JsonValue) -> JsonValue:
        raise RuntimeError('private')

    async def wait(_: RequestContext, __: AuthorizationResult, ___: JsonValue) -> JsonValue:
        await stuck_release.wait()
        return None

    frames = await open_stdio_session(
        await build_registration(stream),
        None,
        StdioCommandRequest(request_id='stuck', command_id='wait'),
        StdioRunRequest(request_id='run', agent_id='writer', request=AgentRunRequest(prompt='Go.')),
        StdioCommandRequest(request_id='normal', command_id='normal', arguments='after the run'),
        StdioCommandRequest(request_id='quick', command_id='quick', arguments='during the run'),
        'quick',
        StdioCommandRequest(request_id='failed', command_id='fail'),
        'failed',
        run_release.set,
        'normal',
        stuck_release.set,
        'stuck',
        commands=(
            CommandRegistration(id='normal', description='Answer in order.', handler=answer),
            CommandRegistration(id='quick', description='Answer at once.', handler=answer, concurrent=True),
            CommandRegistration(id='fail', description='Fail at once.', handler=fail, concurrent=True),
            CommandRegistration(id='wait', description='Wait beside the others.', handler=wait, concurrent=True),
        ),
    )

    ended = [frame for frame in frames if frame['type'] in ('command_result', 'run_result', 'error')]
    assert [frame['request_id'] for frame in ended] == ['quick', 'failed', 'run', 'normal', 'stuck']
    assert (ended[0]['result'], ended[3]['result']) == ('during the run', 'after the run')
    assert ended[1]['error'] == {'code': 'command_failed', 'message': 'Command execution failed'}


async def test_a_command_reports_the_text_of_a_run_error_and_the_client_loss_comes_before_the_wait() -> None:
    order: list[str] = []

    async def refuse(_: RequestContext, __: AuthorizationResult, ___: JsonValue) -> JsonValue:
        raise AgentRunInputError('The session is open in another process')

    async def shut_down() -> None:
        order.append('shutdown')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # pragma: no cover
        del messages, info
        yield 'unused'

    frames = await open_stdio_session(
        await build_registration(stream),
        None,
        StdioCommandRequest(request_id='refused', command_id='refuse'),
        'refused',
        commands=(CommandRegistration(id='refuse', description='Refuse.', handler=refuse),),
        disconnected=lambda: order.append('disconnected'),
        shutdown=shut_down,
    )

    assert frames[-1]['error'] == {'code': 'command_failed', 'message': 'The session is open in another process'}
    assert order == ['disconnected', 'shutdown']


async def test_the_server_ends_a_hanging_command_after_the_grace_time_and_waits_for_its_last_write() -> None:
    order: list[str] = []

    async def finish(_: RequestContext, __: AuthorizationResult, ___: JsonValue) -> JsonValue:
        await asyncio.sleep(0.05)
        return 'finished'

    async def hang(_: RequestContext, __: AuthorizationResult, ___: JsonValue) -> JsonValue:
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.05)
            order.append('saved')

    async def shut_down() -> None:
        order.append('shutdown')

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # pragma: no cover
        del messages, info
        yield 'unused'

    frames = await open_stdio_session(
        await build_registration(stream),
        None,
        StdioCommandRequest(request_id='finish', command_id='finish'),
        StdioCommandRequest(request_id='hang', command_id='hang'),
        StdioCommandRequest(request_id='queued', command_id='finish'),
        commands=(
            CommandRegistration(id='finish', description='End in the grace time.', handler=finish),
            CommandRegistration(id='hang', description='Never end.', handler=hang),
        ),
        config=ServerConfig(shutdown_grace_seconds=1),
        shutdown=shut_down,
    )

    assert [(frame['request_id'], frame['result']) for frame in frames] == [('finish', 'finished')]
    assert order == ['saved', 'shutdown']
