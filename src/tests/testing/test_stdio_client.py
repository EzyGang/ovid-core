import asyncio
import os
import sys
from functools import partial
from pathlib import Path

import pytest
from pydantic import JsonValue

from ovid_core import AgentDefinition, AgentFactory
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import AgentMessage
from ovid_core.routing import ModelRef
from ovid_core.server import (
    AgentRegistration,
    AgentRunRequest,
    ApplicationEvent,
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    ServerEventHub,
    StdioAgentServer,
    StdioCancelRequest,
    StdioRunRequest,
    allow_parent_process,
    create_stdio_server,
)
from ovid_core.testing import ScriptedModel, StdioRequestError, open_stdio_client, open_stdio_process


_SERVER = Path(__file__).parents[1] / 'server/stdio_agent_server.py'


async def build_server(
    model: ScriptedModel, *commands: CommandRegistration, events: ServerEventHub | None = None
) -> StdioAgentServer:
    config = OvidConfig(models={'default': ModelConfig(provider='test', model='scripted')})
    agent = await AgentFactory(config=config, model_factory=model).build(
        AgentDefinition(model=ModelRef(name='default'), deps_type=type(None), output_type=str)
    )
    return create_stdio_server(
        agents=(AgentRegistration(id='writer', description='Write.', agent=agent),),
        commands=commands,
        authorize=allow_parent_process,
        events=events,
    )


async def test_two_clients_run_beside_each_other_and_a_command_answers_during_a_run() -> None:
    hub, release = ServerEventHub(), asyncio.Event()

    async def hold(_: tuple[AgentMessage, ...]) -> str:
        await release.wait()
        return 'Held.'

    async def finish(_: RequestContext, __: AuthorizationResult, arguments: JsonValue) -> JsonValue:
        hub.publish(ApplicationEvent(event='app.status', payload={'text': 'finish'}))
        release.set()
        return arguments

    command = CommandRegistration(id='finish', description='End the run.', handler=finish, concurrent=True)
    server = await build_server(ScriptedModel(hold), command, events=hub)
    second_server = await build_server(ScriptedModel('Other.', 'More.'))

    async with open_stdio_client(server.run) as client, open_stdio_client(second_server.run) as second:
        initialized = await client.initialize()
        running = asyncio.create_task(client.run('writer', 'Start.'))
        await client.wait_for_event('run_started')
        other = await second.run('writer', 'Start.')
        continued = await second.run('writer', 'Go on.', conversation_id=other.conversation_id)
        finished = await client.run_command('finish', 'now')
        event = await client.wait_for_event('app.status')
        result = await running
        with pytest.raises(StdioRequestError, match='command_not_found') as unknown:
            await client.run_command('missing')

    assert [agent.id for agent in initialized.agents] == ['writer']
    assert (other.output, finished, result.output) == ('Other.', 'now', 'Held.')
    assert (continued.output, continued.conversation_id) == ('More.', other.conversation_id)
    assert event == ApplicationEvent(event='app.status', payload={'text': 'finish'})
    assert event in client.events
    assert (client.errors, second.errors) == ([unknown.value.error], [])


async def test_a_request_without_a_wait_can_be_cancelled() -> None:
    async def hold(_: tuple[AgentMessage, ...]) -> str:
        await asyncio.Event().wait()
        raise AssertionError('unreachable')

    server = await build_server(ScriptedModel(hold))
    async with open_stdio_client(server.run) as client:
        await client.send(StdioRunRequest(request_id='mine', agent_id='writer', request=AgentRunRequest(prompt='Go.')))
        await client.wait_for_event('run_started')
        await client.send(StdioCancelRequest(request_id='stop', target_request_id='mine'))
        await client.wait_for_event('run_failed')

    assert [error.code for error in client.errors] == ['run_cancelled']


async def test_an_error_of_the_server_reaches_the_test() -> None:
    async def fail() -> None:
        raise RuntimeError('no configuration')

    async def hang() -> None:
        await asyncio.Event().wait()

    with pytest.raises(RuntimeError, match='no configuration'):
        async with open_stdio_client(fail):
            pass
    with pytest.raises(AssertionError, match='ended without the expected response') as ended:
        async with open_stdio_client(fail) as client:
            await client.initialize()
    with pytest.raises(TimeoutError):
        async with open_stdio_client(hang, timeout_seconds=0.01) as client:
            await client.initialize()

    assert isinstance(ended.value.__cause__, RuntimeError)


async def test_a_process_serves_requests_until_the_block_ends(capfd: pytest.CaptureFixture[str]) -> None:
    async with open_stdio_process(sys.executable, _SERVER) as client:
        initialized = await client.initialize()
        result = await client.run('writer', 'Write.')
        inspected = await client.run_command('inspect', 'state')

    assert ([agent.id for agent in initialized.agents], result.output) == (['writer'], 'Hello server')
    assert inspected == {'arguments': 'state', 'method': 'STDIO', 'principal': 'subprocess'}
    assert 'text_delta' in {event.kind for event in client.events}
    assert capfd.readouterr().err == ''


async def test_a_process_that_fails_or_hangs_ends_the_block_with_an_error(tmp_path: Path) -> None:
    script = 'import os, pathlib, sys; pathlib.Path("started").touch(); sys.exit(int(os.environ["EXIT"]))'
    start = partial(open_stdio_process, sys.executable, '-c', cwd=tmp_path, environment={**os.environ, 'EXIT': '3'})

    with pytest.raises(AssertionError, match='exit code 3'):
        async with start(script):
            pass
    with pytest.raises(AssertionError, match='ended without the expected response'):
        async with start(script) as client:
            await client.initialize()
    with pytest.raises(TimeoutError):
        async with start('input(); input()', timeout_seconds=1) as client:
            await client.initialize()

    assert (tmp_path / 'started').exists()
