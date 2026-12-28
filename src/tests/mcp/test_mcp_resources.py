from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import LoadCapabilityCallPart, ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pytest_mock import MockerFixture

import tests.support.integration_consumer as consumer
from ovid_core.adapters.pydantic_ai import adapt_integration_capability
from ovid_core.mcp import (
    MCPHTTPTransportConfig,
    MCPOAuthRecord,
    MCPServerCapability,
    MCPServerConfig,
    MCPStdioTransportConfig,
    MCPValues,
    create_mcp_capability,
)
from ovid_core.messages import ToolReturnPart
from ovid_core.oauth import MemoryTokenStore
from ovid_core.permissions import PermissionPolicy
from ovid_core.runtime import DeferredRunResult
from ovid_core.runtime.events import CapabilityEvent
from tests.mcp.oauth_server import FakeOAuthServer, serve_fake_oauth_server
from tests.mcp.test_mcp_oauth import sign_in
from tests.support.agent_helpers import create_agent_factory


@pytest.fixture
async def fake() -> AsyncIterator[FakeOAuthServer]:
    async with serve_fake_oauth_server() as server:
        yield server


def build_model(calls: tuple[ModelResponse, ...], seen: list[set[str]]) -> FunctionModel:
    responses = iter((*calls, ModelResponse(parts=(TextPart('done'),))))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages
        seen.append({tool.name for tool in info.function_tools})
        return next(responses)

    return FunctionModel(respond)


def call(call_id: str, tool: str, **args: str) -> ModelResponse:
    return ModelResponse(parts=(ToolCallPart(tool, args, call_id),))


def build_load_call() -> ModelResponse:
    return ModelResponse(parts=(LoadCapabilityCallPart(args={'id': 'mcp_resources'}, tool_call_id='load'),))


async def test_resource_tools_page_read_text_and_files_through_the_server_session(fake: FakeOAuthServer) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    remote = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    hidden = MCPServerConfig(id='hidden', transport=MCPStdioTransportConfig(command='missing'), exposure='hidden')
    await sign_in(fake, remote, store)
    seen: list[set[str]] = []
    model = build_model(
        (
            build_load_call(),
            call('first', 'list_mcp_resources', server='remote'),
            call('second', 'list_mcp_resources', server='remote', cursor='2'),
            call('templates', 'list_mcp_resource_templates', server='remote'),
            call('text', 'read_mcp_resource', server='remote', uri='test://doc/0'),
            call('mixed', 'read_mcp_resource', server='remote', uri='test://mixed'),
            call('hidden', 'list_mcp_resources', server='hidden'),
        ),
        seen,
    )
    factory = create_agent_factory({'primary': model}, mcp_servers=(remote, hidden), mcp_token_stores=lambda _: store)
    agent = await factory.build(consumer.build_integration_definition(()))

    result = await agent.run('Read resources.', deps=None)

    returns = {
        part.tool_call_id: part
        for message in result.messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    first, second = returns['first'].content, returns['second'].content
    assert isinstance(first, dict) and isinstance(second, dict)
    assert first['server'] == 'remote'
    assert [item['uri'] for item in first['resources']] == ['test://doc/0', 'test://doc/1']
    assert (first['next_cursor'], second['next_cursor']) == ('2', None)
    assert [item['uri'] for item in second['resources']] == ['test://doc/2']
    assert returns['templates'].content['templates'][0]['uri_template'] == 'test://doc/{index}'
    assert returns['text'].content == {
        'server': 'remote',
        'uri': 'test://doc/0',
        'text': ['first document'],
        'files': 0,
    }
    mixed = returns['mixed'].content
    assert isinstance(mixed, list)
    assert mixed[0] == {'server': 'remote', 'uri': 'test://mixed', 'text': ['caption'], 'files': 2}
    assert [item['media_type'] for item in mixed[1:]] == ['image/png', 'application/octet-stream']
    assert returns['hidden'].outcome == 'retried'
    assert 'list_mcp_resources' not in seen[0] and {'list_mcp_resources', 'whoami'} <= seen[1]
    assert result.output == 'done'


async def test_a_policy_asks_only_for_a_resource_in_a_restricted_folder(fake: FakeOAuthServer, tmp_path: Path) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    remote = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    await sign_in(fake, remote, store)
    reads = ModelResponse(
        parts=(
            ToolCallPart('list_mcp_resources', {'server': 'remote'}, 'list'),
            ToolCallPart('read_mcp_resource', {'server': 'remote', 'uri': 'test://doc/0'}, 'open'),
            ToolCallPart('read_mcp_resource', {'server': 'remote', 'uri': f'file://{tmp_path}/secret/a'}, 'secret'),
        )
    )
    model = build_model((build_load_call(), reads), [])
    factory = create_agent_factory({'primary': model}, mcp_servers=(remote,), mcp_token_stores=lambda _: store)
    policy = PermissionPolicy(workspace=tmp_path, restricted_folders=('secret',))
    agent = await factory.build(replace(consumer.build_integration_definition(()), permissions=policy))

    result = await agent.run('Read resources.', deps=None)

    assert isinstance(result, DeferredRunResult)
    assert [call.tool_call_id for call in result.requests.calls] == ['secret']


async def test_run_starts_without_a_server_that_needs_sign_in_and_reports_it_once(fake: FakeOAuthServer) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    direct = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    deferred = MCPServerConfig(id='later', transport=MCPHTTPTransportConfig(url=fake.mcp_url), exposure='deferred')
    seen: list[set[str]] = []
    steps = iter(
        (
            {0: DeltaToolCall(name='load_capability', json_args='{"id": "mcp_resources"}', tool_call_id='load')},
            {0: DeltaToolCall(name='list_mcp_resources', json_args='{"server": "remote"}', tool_call_id='list')},
            'done',
        )
    )

    async def stream_steps(
        messages: list[ModelMessage], info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        del messages
        seen.append({tool.name for tool in info.function_tools})
        yield next(steps)

    model = FunctionModel(stream_function=stream_steps)
    factory = create_agent_factory({'primary': model}, mcp_servers=(direct, deferred), mcp_token_stores=lambda _: store)
    agent = await factory.build(consumer.build_integration_definition(()))

    async with agent.stream('Use the server.', deps=None) as stream:
        events = [event async for event in stream]
        result = stream.result

    warnings = [
        event for event in events if isinstance(event, CapabilityEvent) and event.event == 'ovid.mcp_sign_in_required'
    ]
    returns = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert [(event.event, event.capability_id, event.payload) for event in warnings] == [
        ('ovid.mcp_sign_in_required', 'remote', {'server_id': 'remote'}),
        ('ovid.mcp_sign_in_required', 'later', {'server_id': 'later'}),
    ]
    assert returns[-1].content == 'MCP server remote needs sign-in. Ask the user to run /mcp login remote.'
    assert 'whoami' not in set().union(*seen)
    assert result.output == 'done'


async def test_a_resource_tool_names_a_server_that_does_not_start_and_the_run_continues() -> None:
    closed = MCPServerConfig(
        id='closed',
        transport=MCPHTTPTransportConfig(
            url='http://127.0.0.1:9/mcp?token=hidden', headers=MCPValues(plain={'Authorization': 'x'})
        ),
    )
    read = call('read', 'read_mcp_resource', server='closed', uri='test://doc/0')
    model = build_model((build_load_call(), read), [])
    factory = create_agent_factory({'primary': model}, mcp_servers=(closed,))
    agent = await factory.build(consumer.build_integration_definition(()))

    result = await agent.run('Use the server.', deps=None)

    returns = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert result.output == 'done'
    assert returns[-1].content == 'MCP server closed is not available: the connection failed.'


async def test_a_resource_error_of_a_server_that_answers_stays_the_original_error(
    fake: FakeOAuthServer, mocker: MockerFixture
) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    config = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    await sign_in(fake, config, store)
    server: MCPServerCapability[None] = await create_mcp_capability(config, token_store=store)
    adapt_integration_capability(server)
    mocker.patch.object(MCPToolset, 'read_resource', side_effect=ValueError('unknown resource'))

    with pytest.raises(ValueError, match='unknown resource'):
        await server._connection[0].read_resource('test://nope')


async def test_server_without_resources_gives_empty_results(fake: FakeOAuthServer, mocker: MockerFixture) -> None:
    store = MemoryTokenStore[MCPOAuthRecord]()
    config = MCPServerConfig(id='remote', transport=MCPHTTPTransportConfig(url=fake.mcp_url))
    await sign_in(fake, config, store)
    server: MCPServerCapability[None] = await create_mcp_capability(config, token_store=store)
    adapt_integration_capability(server)
    connection = server._connection[0]
    adapt_integration_capability(server)
    assert server._connection == [connection]
    mocker.patch.object(
        MCPToolset, 'capabilities', new_callable=mocker.PropertyMock, return_value=mocker.Mock(resources=False)
    )

    assert (await connection.list_resources(None)).resources == ()
    assert (await connection.list_resource_templates(None)).templates == ()
    assert await connection.read_resource('test://doc/0') == ()
