import sys
from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from mcp import MCPError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pytest_mock import MockerFixture

import tests.support.integration_consumer as consumer
from ovid_core.errors import AgentRunError
from ovid_core.mcp import MCPExposure, MCPServerConfig, MCPSignInRequiredError, MCPStdioTransportConfig, MCPValues
from ovid_core.messages import ToolReturnPart
from ovid_core.runtime.events import CapabilityEvent
from tests.support.agent_helpers import create_agent_factory


_HEALTHY = MCPStdioTransportConfig(command=sys.executable, args=(str(Path(__file__).with_name('mcp_server.py')),))


async def run_servers(
    *servers: MCPServerConfig, calls: tuple[str, ...] = ()
) -> tuple[list[CapabilityEvent], list[ToolReturnPart], list[set[str]]]:
    """Run one prompt that calls each tool in `calls`, and return the server events, the results and the tools."""
    steps = iter(calls)
    seen: list[set[str]] = []

    async def stream_steps(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        del messages
        seen.append({tool.name for tool in info.function_tools})
        name = next(steps, None)
        yield 'done' if name is None else {0: DeltaToolCall(name=name, json_args='{}', tool_call_id=f'c{len(seen)}')}

    factory = create_agent_factory({'primary': FunctionModel(stream_function=stream_steps)}, mcp_servers=servers)
    agent = await factory.build(consumer.build_integration_definition(()))
    async with agent.stream('Use the servers.', deps=None) as stream:
        events = [event async for event in stream]
        result = stream.result

    assert result.output == 'done'
    reported = [event for event in events if isinstance(event, CapabilityEvent) and event.event.startswith('ovid.mcp')]
    returns = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    return reported, returns, seen


@pytest.mark.parametrize('exposure', ['direct', 'deferred', 'code'])
@pytest.mark.parametrize(
    ('command', 'reason'),
    [
        (sys.executable, 'the connection closed'),
        ('missing-command-secret', 'the command or its working folder does not exist'),
        (__file__, 'the command is not executable'),
        # The file is executable on Unix, but no system knows its format.
        ('unknown-format', 'the command is not executable'),
    ],
)
async def test_a_server_that_does_not_start_leaves_the_run_and_the_other_server_alive(
    tmp_path: Path, exposure: MCPExposure, command: str, reason: str
) -> None:
    unknown = tmp_path / 'unknown-format'
    unknown.write_bytes(b'\x7f')
    unknown.chmod(0o755)
    broken = MCPServerConfig(
        id='files',
        transport=MCPStdioTransportConfig(
            command=str(tmp_path / command),
            args=('-c', 'raise SystemExit("secret")'),
            environment=MCPValues(plain={'TOKEN': 'secret'}),
        ),
        exposure=exposure,
    )
    healthy = MCPServerConfig(id='healthy', transport=_HEALTHY, include_tools=('excluded',))

    events, returns, seen = await run_servers(broken, healthy, calls=('excluded',))

    assert [(event.event, event.capability_id, event.payload) for event in events] == [
        ('ovid.mcp_server_unavailable', 'files', {'server_id': 'files', 'reason': reason})
    ]
    assert [part.outcome for part in returns] == ['success']
    assert all('excluded' in tools for tools in seen)


async def test_a_server_that_ends_during_a_run_gives_each_later_call_a_failed_result() -> None:
    server = MCPServerConfig(id='files', transport=_HEALTHY, include_tools=('stop_server', 'excluded'))

    events, returns, _ = await run_servers(server, calls=('excluded', 'stop_server', *('excluded',) * 4))

    failure = 'MCP server files is not available: the connection closed.'
    assert events == []
    assert [part.outcome for part in returns] == ['success', *('failed',) * 5]
    assert {part.content for part in returns[1:]} == {failure}


@pytest.mark.parametrize(
    ('error', 'message'),
    [
        (
            httpx2.ConnectError('https://host/?token=secret'),
            'MCP server files is not available: the connection failed.',
        ),
        (
            MCPSignInRequiredError('files'),
            'MCP server files needs sign-in. Ask the user to run /mcp login files.',
        ),
    ],
)
async def test_a_lost_http_connection_gives_the_call_a_failed_result(
    mocker: MockerFixture, error: Exception, message: str
) -> None:
    mocker.patch.object(MCPToolset, 'call_tool', side_effect=error)
    server = MCPServerConfig(id='files', transport=_HEALTHY, include_tools=('excluded',))

    _, returns, _ = await run_servers(server, calls=('excluded',))

    assert [(part.outcome, part.content) for part in returns] == [('failed', message)]


async def test_an_error_of_a_server_that_still_answers_is_not_a_connection_failure(mocker: MockerFixture) -> None:
    mocker.patch.object(MCPToolset, 'call_tool', side_effect=ValueError('broken result'))
    server = MCPServerConfig(id='files', transport=_HEALTHY, include_tools=('excluded',))

    with pytest.raises(AgentRunError, match='Agent run failed'):
        await run_servers(server, calls=('excluded',))


@pytest.mark.parametrize(
    ('error', 'reason'),
    [
        (TimeoutError(), 'the server did not answer in time'),
        (MCPError(code=-32603, message='secret'), 'the server gave an error at the start'),
    ],
)
async def test_a_server_that_cannot_list_its_tools_is_not_available(
    mocker: MockerFixture, error: Exception, reason: str
) -> None:
    mocker.patch.object(MCPToolset, 'list_tools', side_effect=error)
    server = MCPServerConfig(id='files', transport=_HEALTHY)

    events, _, _ = await run_servers(server)

    assert [event.payload for event in events] == [{'server_id': 'files', 'reason': reason}]
