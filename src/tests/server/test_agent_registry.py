from dataclasses import replace

import pytest
from pydantic import JsonValue
from pydantic_ai.models.test import TestModel

from ovid_core import AgentDefinition
from ovid_core.routing import ModelRef
from ovid_core.server import (
    AgentRegistration,
    AgentRegistry,
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    allow_parent_process,
    create_agent_app,
    create_stdio_server,
)
from ovid_core.testing import open_stdio_client
from tests.server.server_helpers import allow, build_registration, open_server_client
from tests.support.agent_helpers import create_agent_factory


async def test_registry_rejects_duplicate_batches_without_partial_registration() -> None:
    registration = await build_registration()
    registry = AgentRegistry((registration,))
    other = replace(registration, id='other')
    with pytest.raises(ValueError):
        registry.register((other, registration))
    assert tuple(registry) == (registration,)
    assert len(registry) == 1
    assert registry.get('other') is None
    assert registry.get(registration.id) is registration
    with pytest.raises(ValueError):
        registry.register((other, other))
    assert tuple(registry) == (registration,)
    assert registry.get('other') is None
    registry.register((other,))
    assert registry[:] == [registration, other]
    assert len(registry) == 2
    assert registry.get('other') is other


async def test_http_resolves_agents_registered_after_server_creation() -> None:
    registry = AgentRegistry()
    app = create_agent_app(agents=registry, authorize=allow)
    async with open_server_client(app) as client:
        before = await client.post('/agents/writer/events', json={'prompt': 'Write.'})
        assert 'agent_not_found' in before.text
        registry.register((await build_registration(),))
        denied = await client.post('/agents/writer/events', json={'prompt': 'Write.'})
        assert 'forbidden' in denied.text
        response = await client.post(
            '/agents/writer/events',
            json={'prompt': 'Write.'},
            headers={'Authorization': 'Bearer allowed'},
        )
    assert '"output":"Hello server"' in response.text
    assert 'event: run_result' in response.text


async def test_stdio_discovers_and_runs_agent_registered_by_setup_command() -> None:
    registry = AgentRegistry()
    registration = await build_registration()

    async def activate(context: RequestContext, authorization: AuthorizationResult, arguments: JsonValue) -> JsonValue:
        registry.register((registration,))
        return None

    server = create_stdio_server(
        agents=registry,
        authorize=allow_parent_process,
        commands=(CommandRegistration(id='activate', description='Activate agent.', handler=activate),),
    )
    async with open_stdio_client(server.run) as client:
        assert (await client.initialize()).agents == ()
        await client.run_command('activate')
        assert [agent.id for agent in (await client.initialize()).agents] == ['writer']
        assert (await client.run('writer', 'Write.')).output == 'Hello server'


async def test_only_an_agent_without_dependencies_can_leave_out_the_factory() -> None:
    registration = await build_registration()
    definition = AgentDefinition[None, str](model=ModelRef(name='primary'), deps_type=type(None), output_type=str)
    plain = await create_agent_factory({'primary': TestModel(custom_output_text='Plain.')}).build(definition)

    with pytest.raises(ValueError, match="agent 'writer' needs a dependencies factory"):
        AgentRegistration(id='writer', description='Write.', agent=registration.agent)
    server = create_stdio_server(
        agents=(AgentRegistration(id='plain', description='Answer.', agent=plain),), authorize=allow_parent_process
    )
    async with open_stdio_client(server.run) as client:
        assert (await client.run('plain', 'Start.')).output == 'Plain.'


async def test_the_callback_for_a_parent_process_refuses_each_http_request() -> None:
    app = create_agent_app(agents=(await build_registration(),), authorize=allow_parent_process)

    async with open_server_client(app) as client:
        refused = await client.post('/agents/writer/events', json={'prompt': 'Write.'})

    assert '"code":"forbidden"' in refused.text
