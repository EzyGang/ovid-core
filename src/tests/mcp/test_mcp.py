import asyncio
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from fastmcp.client.transports import StreamableHttpTransport
from pydantic import ValidationError
from pydantic_ai.capabilities import Capability
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import WrapperToolset
from pytest_mock import MockerFixture

import tests.support.integration_consumer as consumer
from ovid_core import AgentConstructionError, CredentialError
from ovid_core.adapters.pydantic_ai import adapt_integration_capability, inspect_mcp_server
from ovid_core.credentials import EnvironmentCredentialRef, EnvironmentCredentialResolver
from ovid_core.hooks import Deny
from ovid_core.mcp import (
    MCPHTTPTransportConfig,
    MCPServerCapability,
    MCPServerConfig,
    MCPStdioTransportConfig,
    MCPValues,
    create_mcp_capability,
)
from ovid_core.messages import ToolReturnPart
from tests.support.agent_helpers import create_agent_factory
from tests.support.hook_consumer import DecisionHook
from tests.support.leak_consumer import LABEL, SECRET, LeakRun


_SERVER_PATH = Path(__file__).with_name('mcp_server.py')


def build_stdio_config(
    *,
    include_tools: tuple[str, ...],
    environment: MCPValues,
) -> MCPServerConfig:
    return MCPServerConfig(
        id='test-mcp',
        transport=MCPStdioTransportConfig(
            command=sys.executable,
            args=(str(_SERVER_PATH),),
            environment=environment,
        ),
        include_tools=include_tools,
        namespace='server',
    )


async def test_stdio_mcp_resolves_credentials_filters_namespaces_and_executes() -> None:
    config = build_stdio_config(
        include_tools=('credential_loaded',),
        environment=MCPValues(credentials={'MCP_TEST_SECRET': EnvironmentCredentialRef(variable='MCP_TEST_SECRET')}),
    )
    resolver = EnvironmentCredentialResolver({'MCP_TEST_SECRET': 'mcp-secret'})
    capability: MCPServerCapability[None] = await create_mcp_capability(config, resolver=resolver)
    model = TestModel(call_tools=['server_credential_loaded'])
    definition = consumer.build_integration_definition((capability,))
    agent = await create_agent_factory({'primary': model}).build(definition)
    result = await agent.run('Check the credential.', deps=None)
    parameters = model.last_model_request_parameters

    assert result.usage.tool_calls == 1
    assert parameters is not None
    assert [tool.name for tool in parameters.function_tools] == ['server_credential_loaded']
    assert 'true' in result.messages[-1].model_dump_json().lower()
    assert 'mcp-secret' not in repr(capability)
    assert 'mcp-secret' not in config.model_dump_json()


async def test_agent_hook_denies_an_mcp_tool_call_and_sees_its_source_and_capability() -> None:
    capability: MCPServerCapability[None] = await create_mcp_capability(
        build_stdio_config(include_tools=('credential_loaded',), environment=MCPValues())
    )
    hook = DecisionHook[None](Deny(message='blocked'))
    definition = replace(consumer.build_integration_definition((capability,)), hooks=(hook,))
    agent = await create_agent_factory({'primary': TestModel(call_tools=['server_credential_loaded'])}).build(
        definition
    )

    result = await agent.run('Check the credential.', deps=None)

    returns = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert [(part.outcome, part.content) for part in returns] == [('denied', 'blocked')]
    assert [(call.tool_name, call.source, call.capability_id, call.tool_id) for call in hook.calls] == [
        ('server_credential_loaded', 'mcp', 'test-mcp', None)
    ]


async def test_the_error_text_of_an_mcp_tool_shows_no_secret() -> None:
    capability: MCPServerCapability[None] = await create_mcp_capability(
        build_stdio_config(
            include_tools=('fail_with_credential',), environment=MCPValues(plain={'MCP_TEST_SECRET': SECRET})
        )
    )

    run = await LeakRun(tool='server_fail_with_credential').run(capabilities=(capability,), arguments={})

    assert f'The token {LABEL} is expired' in run.exits
    assert 'sk-live' not in run.exits


async def test_mcp_inspection_launches_server_and_reports_effective_tools() -> None:
    inspection = await inspect_mcp_server(
        build_stdio_config(include_tools=('credential_loaded',), environment=MCPValues())
    )

    assert inspection.id == 'test-mcp'
    assert inspection.tools == ('server_credential_loaded',)


async def test_mcp_inspection_redacts_connection_failures() -> None:
    config = MCPServerConfig(
        id='missing',
        transport=MCPStdioTransportConfig(command='ovid-core-command-that-does-not-exist'),
    )

    reason = 'the command or its working folder does not exist'
    with pytest.raises(AgentConstructionError, match=f'^MCP server inspection failed: {reason}$') as captured:
        await inspect_mcp_server(config)

    assert 'ovid-core-command-that-does-not-exist' not in repr(captured.value)


async def test_stdio_mcp_cancellation_propagates_and_closes_the_transport(tmp_path: Path) -> None:
    marker = tmp_path / 'started'
    config = build_stdio_config(
        include_tools=('wait_forever',),
        environment=MCPValues(plain={'MCP_MARKER': str(marker)}),
    )
    capability: MCPServerCapability[None] = await create_mcp_capability(config)
    model = TestModel(call_tools=['server_wait_forever'])
    agent = await create_agent_factory({'primary': model}).build(consumer.build_integration_definition((capability,)))
    task = asyncio.create_task(agent.run('Wait.', deps=None))

    for _ in range(200):
        if marker.exists():
            break
        await asyncio.sleep(0.01)

    assert marker.exists()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_http_mcp_resolves_headers_and_builds_explicit_local_toolset() -> None:
    config = MCPServerConfig(
        id='remote',
        transport=MCPHTTPTransportConfig(
            url='https://example.com/mcp',
            headers=MCPValues(
                plain={'X-Client': 'ovid'},
                credentials={'Authorization': EnvironmentCredentialRef(variable='MCP_AUTH')},
            ),
        ),
        include_instructions=False,
    )
    capability: MCPServerCapability[None] = await create_mcp_capability(
        config,
        resolver=EnvironmentCredentialResolver({'MCP_AUTH': 'Bearer mcp-secret'}),
    )
    adapted = adapt_integration_capability(capability)

    assert isinstance(adapted, Capability)
    guard = adapted.get_toolset()
    assert isinstance(guard, WrapperToolset)
    toolset = guard.wrapped
    assert isinstance(toolset, MCPToolset)
    transport = toolset.client.transport
    assert isinstance(transport, StreamableHttpTransport)
    assert transport.url == 'https://example.com/mcp'
    assert transport.headers == {'X-Client': 'ovid', 'Authorization': 'Bearer mcp-secret'}
    assert toolset.include_instructions is False


async def test_mcp_configuration_rejects_ambiguous_or_unresolved_credentials() -> None:
    with pytest.raises(ValidationError, match='plain and credential'):
        MCPValues(
            plain={'TOKEN': 'literal'},
            credentials={'TOKEN': EnvironmentCredentialRef(variable='TOKEN')},
        )

    config = build_stdio_config(
        include_tools=(),
        environment=MCPValues(credentials={'TOKEN': EnvironmentCredentialRef(variable='TOKEN')}),
    )
    with pytest.raises(CredentialError, match='require a credential resolver'):
        await create_mcp_capability(config)


async def test_mcp_adapter_redacts_construction_failures(
    mocker: MockerFixture,
) -> None:
    config = MCPServerConfig(
        id='remote',
        transport=MCPHTTPTransportConfig(url='https://example.com/mcp'),
    )
    capability: MCPServerCapability[None] = await create_mcp_capability(config)
    mocker.patch(
        'ovid_core.adapters.pydantic_ai.mcp.MCPToolset',
        side_effect=ValueError('secret backend detail'),
    )

    with pytest.raises(AgentConstructionError, match='MCP capability construction failed') as captured:
        adapt_integration_capability(capability)

    assert 'secret backend detail' not in repr(captured.value)
