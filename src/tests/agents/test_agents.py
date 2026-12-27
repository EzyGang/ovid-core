from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from pydantic_ai import Agent, InstrumentationSettings
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pytest_mock import MockerFixture

import tests.support.agent_consumer as consumer
from ovid_core import (
    AgentDefinition,
    AgentFactory,
    AgentRunError,
    AgentRunPolicy,
    ModelResolutionError,
    ObservabilityConfig,
    OvidAgent,
)
from ovid_core.capabilities import BaseCapability
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.mcp import MCPHTTPTransportConfig, MCPServerConfig
from ovid_core.routing import ModelRef, ModelRouteRef
from ovid_core.tools import ToolApproval, ToolPresentation
from tests.support.agent_consumer import AddTool, AgentDependencies, RecordingHook
from tests.support.agent_helpers import create_agent_factory, create_structured_test_model, fail_request
from tests.support.helpers import CONVERSATION_ID, RUN_ID


async def stream_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    del messages, info
    yield 'Hello'
    yield ' world'


class ApprovalAddTool(AddTool):
    approval = ToolApproval(required=True, reason='Approve addition')


class PresentedAddTool(AddTool):
    timeout_seconds = 4.0
    defer_loading = True
    presentation = ToolPresentation(wire_name='sum')


@pytest.mark.asyncio
async def test_factory_builds_basic_agent_from_final_config() -> None:
    config = OvidConfig(models={'primary': ModelConfig(provider='test', model='test')})
    factory = AgentFactory(config=config)
    agent = await factory.build(
        AgentDefinition[None, str](
            model=ModelRef(name='primary'),
            deps_type=type(None),
            output_type=str,
        )
    )

    result = await agent.run('Hello.', deps=None)

    assert result.output == 'success (no tool calls)'
    assert agent.diagnostics.selected_model == 'primary'


@pytest.mark.asyncio
async def test_factory_applies_agent_tool_approval_override() -> None:
    model = create_structured_test_model()
    tool_approval = ToolApproval(required=False, reason='Application permits all Ovid tools')
    definition = replace(
        consumer.build_structured_definition(
            model=ModelRef(name='primary'),
            tool=ApprovalAddTool(),
            hook=RecordingHook(),
        ),
        tool_approval=tool_approval,
    )
    agent = await create_agent_factory({'primary': model}).build(definition)

    result = await agent.run('Add values.', deps=AgentDependencies(prefix='consumer'))

    assert result.output.value == 'done'
    assert agent.diagnostics.tool_approval == tool_approval
    assert model.last_model_request_parameters is not None
    assert model.last_model_request_parameters.function_tools[0].kind == 'function'


@pytest.mark.asyncio
async def test_factory_exposes_extension_context_before_compilation() -> None:
    model = TestModel(
        call_tools=['sum'],
        custom_output_args={'value': 'done'},
        model_name='working',
    )
    factory = create_agent_factory({'primary': model})
    definition = replace(
        consumer.build_structured_definition(
            model=ModelRef(name='primary'),
            tool=PresentedAddTool(),
            hook=RecordingHook(),
        ),
        toolsets=(consumer.ConsumerToolset(()),),
        tool_approval=ToolApproval(required=False, reason='Application policy'),
    )

    prepared = await factory.prepare(definition)
    capability = prepared.context.capabilities[0]
    tool = prepared.context.tools[0]
    bound_capability = prepared.definition.capabilities[0]
    source_tool = bound_capability.contributions.tools[0]

    assert capability == bound_capability.build_descriptor(source='caller')
    assert tool == source_tool.build_descriptor(source='arithmetic', approval=prepared.definition.tool_approval)
    toolset = prepared.context.toolsets[0]
    assert toolset == prepared.definition.toolsets[0].build_descriptor(
        source='caller',
        approval=prepared.definition.tool_approval,
    )

    assert prepared.context.model == 'primary'
    assert (capability.id, capability.source, capability.instructions) == (
        'arithmetic',
        'caller',
        ('Use the add tool before answering.',),
    )
    assert (tool.id, tool.name, tool.source) == ('add', 'sum', 'arithmetic')
    assert set(tool.parameters_json_schema['properties']) == {'left', 'right'}
    assert tool.approval.reason == 'Application policy'
    assert tool.timeout_seconds == 4.0
    assert tool.defer_loading
    assert toolset.model_dump() == {
        'id': 'consumer',
        'description': None,
        'dynamic': True,
        'approval': {'required': False, 'reason': 'Application policy', 'metadata': {}},
        'source': 'caller',
    }

    assert factory.extend_prepared(prepared, ()) is prepared
    prepared = factory.extend_prepared(prepared, (BaseCapability(id='late-capability'),))
    prepared = prepared.with_instructions(('Rendered application prompt.',)).with_policy(
        AgentRunPolicy(max_concurrency=2)
    )
    agent = factory.build_prepared(prepared)

    assert prepared.definition.instructions == ('Rendered application prompt.',)
    assert prepared.definition.policy.max_concurrency == 2
    assert prepared.context.capabilities[-1].id == 'late-capability'
    assert agent.diagnostics.selected_model == 'primary'
    assert agent.diagnostics.context_window == 1_000


def test_factory_rejects_api_key_resolver_with_custom_model_factory(mocker: MockerFixture) -> None:
    async def resolve_provider_api_key(model_id: str, provider: str) -> None:
        del model_id, provider

    config = OvidConfig(models={'primary': ModelConfig(provider='test', model='test')})

    with pytest.raises(ValueError, match='default model factory'):
        AgentFactory(
            config=config,
            model_factory=mocker.Mock(),
            provider_api_key=resolve_provider_api_key,
        )


@pytest.mark.asyncio
async def test_factory_compiles_exact_inputs_fallback_diagnostics_and_continuation() -> None:
    failing = FunctionModel(fail_request, model_name='failing')
    working = create_structured_test_model()
    factory = create_agent_factory({'failing': failing, 'working': working}, route=True)
    tool = AddTool()
    hook = RecordingHook()
    agent = await factory.build(
        consumer.build_structured_definition(
            model=ModelRouteRef(name='answer'),
            tool=tool,
            hook=hook,
            policy=AgentRunPolicy(max_concurrency=1),
            observability=ObservabilityConfig(enabled=True),
        )
    )
    deps = AgentDependencies(prefix='consumer')

    result = await agent.run(
        'Add values.',
        deps=deps,
        run_id=RUN_ID,
        conversation_id=CONVERSATION_ID,
    )

    assert result.output.value == 'done'
    assert result.run_id == RUN_ID
    assert result.conversation_id == CONVERSATION_ID
    assert result.usage.request_count == 2
    assert result.usage.models == {'working': 2}
    assert deps.events == ['before:add', 'consumer:add', 'after:add']
    assert agent.diagnostics.provider == 'test'
    assert agent.diagnostics.model == 'failing'
    assert agent.diagnostics.selected_model == 'failing'
    assert agent.diagnostics.fallback_order == ('failing', 'working')
    assert [item.kind for item in agent.diagnostics.extensions] == ['instructions', 'capability', 'tool', 'hook']
    assert 'provider-secret' not in agent.diagnostics.model_dump_json()

    parameters = working.last_model_request_parameters
    assert parameters is not None
    assert [tool.name for tool in parameters.function_tools] == ['add']
    request_instructions = tuple(
        message.instructions for message in result.messages if message.instructions is not None
    )
    assert request_instructions == (
        'Return a structured answer.\n\nUse the add tool before answering.',
        'Return a structured answer.\n\nUse the add tool before answering.',
    )

    continued = await agent.run('Continue.', deps=deps, messages=result.messages)
    assert continued.conversation_id == result.conversation_id
    assert continued.run_id != result.run_id


@pytest.mark.asyncio
async def test_agent_overrides_model_for_one_run_and_stream() -> None:
    primary = TestModel(model_name='primary')
    alternate = TestModel(model_name='alternate')
    factory = create_agent_factory({'primary': primary, 'alternate': alternate})
    agent = await factory.build(consumer.build_text_definition())

    await agent.run(
        'Use the alternate model.',
        deps=AgentDependencies(prefix='alternate'),
        model=ModelRef(name='alternate'),
    )
    async with agent.stream(
        'Use the primary model.',
        deps=AgentDependencies(prefix='primary'),
        model=ModelRef(name='primary'),
    ) as stream:
        _ = [event async for event in stream]

    assert alternate.last_model_request_parameters is not None
    assert primary.last_model_request_parameters is not None


@pytest.mark.asyncio
async def test_direct_agent_rejects_unavailable_model_override(mocker: MockerFixture) -> None:
    factory = create_agent_factory({'primary': create_structured_test_model()})
    built = await factory.build(consumer.build_text_definition())
    agent = OvidAgent(runtime=mocker.Mock(), diagnostics=built.diagnostics)

    with pytest.raises(ModelResolutionError, match='does not support model overrides'):
        await agent.run(
            'Override.',
            deps=AgentDependencies(prefix='override'),
            model=ModelRef(name='primary'),
        )


@pytest.mark.asyncio
async def test_factory_applies_session_model_override_and_configured_mcp() -> None:
    mcp = MCPServerConfig(
        id='configured-mcp',
        transport=MCPHTTPTransportConfig(url='https://mcp.example.com'),
    )
    factory = create_agent_factory(
        {
            'primary': create_structured_test_model(),
            'alternate': create_structured_test_model(),
        },
        mcp_servers=(mcp,),
    )

    agent = await factory.build(
        consumer.build_text_definition(),
        model=ModelRef(name='alternate'),
    )

    assert agent.diagnostics.selected_model == 'alternate'
    assert agent.diagnostics.requested == ModelRef(name='alternate')
    assert [item.id for item in agent.diagnostics.extensions if item.kind == 'capability'] == [
        'configured-mcp',
        'mcp_resources',
        'writing',
    ]


@pytest.mark.asyncio
async def test_instrumentation_preserves_global_defaults_and_supports_per_agent_settings(
    mocker: MockerFixture,
) -> None:
    factory = create_agent_factory({'primary': create_structured_test_model()})
    definition = consumer.build_text_definition()
    instrument = mocker.patch.object(Agent, 'instrument', new_callable=mocker.PropertyMock)

    await factory.build(definition)
    instrument.assert_not_called()

    await factory.build(replace(definition, observability=ObservabilityConfig(enabled=True, include_content=True)))
    settings = instrument.call_args.args[0]

    assert isinstance(settings, InstrumentationSettings)
    assert settings.include_content is True


@pytest.mark.asyncio
async def test_stream_normalizes_ordered_lifecycle_tools_output_and_usage() -> None:
    factory = create_agent_factory({'working': create_structured_test_model()})
    agent = await factory.build(
        consumer.build_structured_definition(model=ModelRef(name='working'), tool=AddTool(), hook=RecordingHook())
    )

    async with agent.stream(
        'Add values.',
        deps=AgentDependencies(prefix='stream'),
        run_id=RUN_ID,
        conversation_id=CONVERSATION_ID,
    ) as stream:
        with pytest.raises(AgentRunError, match='has not completed'):
            _ = stream.result
        events = [event async for event in stream]
        result = stream.result

    assert result.output.value == 'done'
    assert result.usage == events[-1].usage
    assert [event.sequence for event in events] == list(range(len(events)))
    assert [event.kind for event in events] == [
        'run_started',
        'model_request_started',
        'usage_update',
        'tool_call',
        'tool_result',
        'model_request_started',
        'usage_update',
        'usage_update',
        'run_completed',
    ]
    assert all(event.run_id == RUN_ID for event in events)
    assert all(event.conversation_id == CONVERSATION_ID for event in events)
    assert any(part.kind == 'tool_call' for message in result.messages for part in message.parts)
    assert any(part.kind == 'tool_return' for message in result.messages for part in message.parts)


@pytest.mark.asyncio
async def test_text_stream_preserves_deltas_without_implicit_tools() -> None:
    model = FunctionModel(stream_function=stream_text, model_name='text')
    factory = create_agent_factory({'primary': model})
    agent = await factory.build(consumer.build_text_definition())

    async with agent.stream('Write.', deps=AgentDependencies(prefix='text')) as stream:
        events = [event async for event in stream]

    assert ''.join(event.content for event in events if event.kind == 'text_delta') == 'Hello world'
    assert [event.kind for event in events] == [
        'run_started',
        'model_request_started',
        'text_delta',
        'text_delta',
        'usage_update',
        'usage_update',
        'run_completed',
    ]


@pytest.mark.asyncio
async def test_unknown_tool_is_retried_under_default_policy_in_stream_and_history() -> None:
    async def call_unknown_tool_once(
        messages: list[ModelMessage],
        info: AgentInfo,
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        del info
        if len(messages) == 1:
            yield {0: DeltaToolCall(name='missing', json_args='{}', tool_call_id='unknown-tool')}
        else:
            yield 'recovered'

    model = FunctionModel(stream_function=call_unknown_tool_once, model_name='retrying')
    agent = await create_agent_factory({'primary': model}).build(consumer.build_text_definition())

    async with agent.stream('Write.', deps=AgentDependencies(prefix='retry')) as stream:
        streamed = [event for event in [event async for event in stream] if event.kind == 'tool_result']
        result = stream.result
    history = [part for message in result.messages for part in message.parts if part.kind == 'tool_return']

    assert result.output == 'recovered'
    assert [(event.tool_call_id, event.outcome) for event in streamed] == [('unknown-tool', 'retried')]
    assert [(part.tool_call_id, part.outcome) for part in history] == [('unknown-tool', 'retried')]
