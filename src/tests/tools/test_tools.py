from dataclasses import replace
from uuid import uuid4

import pytest
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturn
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from ovid_core import AgentDefinition, AgentRetryPolicy, AgentRunPolicy, ExtensionCollisionError, ToolExecutionError
from ovid_core.adapters.pydantic_ai import PydanticAIToolsetAdapter
from ovid_core.adapters.pydantic_ai.extensions import adapt_agent_extensions
from ovid_core.capabilities import BaseCapability, CapabilityContributions, CapabilityModelSettings
from ovid_core.routing import ModelRef
from ovid_core.tools import ToolApproval, ToolExecutionContext, ToolPresentation, ToolResult
from tests.support.agent_consumer import AddArguments, AddTool, AgentDependencies, RecordingHook, TrackingToolset
from tests.support.agent_helpers import create_agent_factory


class InspectedAddTool(AddTool):
    """Keep the context of the last call."""

    def __init__(self) -> None:
        self.context: ToolExecutionContext[AgentDependencies] | None = None

    async def execute(self, context: ToolExecutionContext[AgentDependencies], arguments: AddArguments) -> ToolResult:
        self.context = context
        result = await super().execute(context, arguments)

        return result.model_copy(update={'metadata': {'prefix': context.run.deps.prefix}})


class GuardedAddTool(InspectedAddTool):
    approval = ToolApproval(required=True, reason='Writes a total', metadata={'risk': 'low'})


class FailingTool(AddTool):
    async def execute(self, context: ToolExecutionContext[AgentDependencies], arguments: AddArguments) -> ToolResult:
        raise ToolExecutionError('controlled failure')


class PinnedAddTool(AddTool):
    presentation = ToolPresentation(wire_name='calculate')

    def __init__(self, value: str) -> None:
        self.value = value

    async def execute(self, context: ToolExecutionContext[AgentDependencies], arguments: AddArguments) -> ToolResult:
        return ToolResult(content=self.value)


def build_upstream_context(
    *,
    approved: bool = False,
    approval_metadata: object = None,
    usage: RunUsage | None = None,
) -> PydanticRunContext[AgentDependencies]:
    return PydanticRunContext(
        deps=AgentDependencies(prefix='sum'),
        model=TestModel(),
        usage=usage or RunUsage(),
        tool_call_id='call-1',
        tool_name='add',
        tool_call_approved=approved,
        tool_call_metadata=approval_metadata,
        run_id=str(uuid4()),
        conversation_id=str(uuid4()),
    )


async def test_toolset_adapter_propagates_identity_usage_approval_and_lifecycle() -> None:
    tool = GuardedAddTool()
    tool.defer_loading = True
    source = TrackingToolset((tool,))
    adapter = PydanticAIToolsetAdapter(source=source)
    context = build_upstream_context(
        approved=True,
        approval_metadata={'reviewer': 'user'},
        usage=RunUsage(requests=2, tool_calls=1, input_tokens=5, output_tokens=3),
    )

    run_adapter = await adapter.for_run(context)
    await run_adapter.__aenter__()
    step_adapter = await run_adapter.for_run_step(context)
    definitions = await step_adapter.get_tools(context)
    result = await step_adapter.call_tool('add', {'left': 2, 'right': 3}, context, definitions['add'])
    await step_adapter.__aexit__(None, None, None)

    assert result == ToolReturn(return_value=5, metadata={'prefix': 'sum'})
    assert definitions['add'].tool_def.kind == 'unapproved'
    assert definitions['add'].tool_def.defer_loading is True
    assert definitions['add'].tool_def.metadata == {
        'ovid_approval': {'required': True, 'reason': 'Writes a total', 'metadata': {'risk': 'low'}},
        'ovid_effect': {'kind': 'external', 'replay': 'unsafe'},
    }
    assert tool.context is not None
    assert tool.context.approved is True
    assert tool.context.approval_metadata == {'reviewer': 'user'}
    assert tool.context.run.usage.request_count == 2
    assert tool.context.run.usage.total_tokens == 8
    assert (source.entered, source.steps, source.exited) == (1, 1, 1)


@pytest.mark.parametrize(
    ('tool_approval', 'expected_kind'),
    (
        (None, 'unapproved'),
        (ToolApproval(required=False, reason='Run without approval'), 'function'),
        (ToolApproval(required=True, reason='Require caller approval'), 'unapproved'),
    ),
)
async def test_toolset_adapter_applies_tool_approval_override(
    tool_approval: ToolApproval | None,
    expected_kind: str,
) -> None:
    tool = GuardedAddTool()
    adapter = PydanticAIToolsetAdapter(
        source=TrackingToolset((tool,)),
        tool_approval=tool_approval,
    )

    definitions = await adapter.get_tools(build_upstream_context())
    definition = definitions['add'].tool_def
    effective_approval = tool.approval if tool_approval is None else tool_approval

    assert definition.kind == expected_kind
    assert definition.metadata == {
        'ovid_approval': effective_approval.model_dump(mode='json'),
        'ovid_effect': {'kind': 'external', 'replay': 'unsafe'},
    }


async def test_host_faults_abort_the_tool_call() -> None:
    context = build_upstream_context()
    adapter = PydanticAIToolsetAdapter(source=TrackingToolset((AddTool(),)))
    definitions = await adapter.get_tools(context)
    arguments = {'left': 1, 'right': 2}

    with pytest.raises(ToolExecutionError, match="Tool 'missing' is not available"):
        await PydanticAIToolsetAdapter(source=TrackingToolset(())).call_tool('missing', {}, context, definitions['add'])
    with pytest.raises(ToolExecutionError, match='did not supply a tool call ID'):
        await adapter.call_tool('add', arguments, replace(context, tool_call_id=None), definitions['add'])
    with pytest.raises(ToolExecutionError, match='did not supply run identity'):
        await adapter.get_tools(replace(context, run_id=None))
    with pytest.raises(ToolExecutionError, match='invalid approval metadata'):
        await adapter.call_tool('add', arguments, replace(context, tool_call_metadata=object()), definitions['add'])
    with pytest.raises(ToolExecutionError, match='invalid tool execution context'):
        await adapter.get_tools(replace(context, run_id='invalid'))
    with pytest.raises(ToolExecutionError, match='invalid tool execution context'):
        await adapter.get_tools(replace(context, usage=RunUsage(input_tokens=-1)))


async def test_capabilities_compile_contributions_and_execute_through_real_agent() -> None:
    tool = InspectedAddTool()
    capability = BaseCapability(
        id='arithmetic',
        contributions=CapabilityContributions(
            instructions=('Use arithmetic when needed.',),
            tools=(tool,),
            toolsets=(TrackingToolset(()),),
            hooks=(RecordingHook(),),
            model_settings=CapabilityModelSettings(values={'temperature': 0}),
        ),
    )
    requests: list[AgentInfo] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        requests.append(info)
        if len(messages) > 1:
            return ModelResponse(parts=(TextPart('done'),))

        return ModelResponse(parts=(ToolCallPart('add', {'left': 2, 'right': 3}, 'call-1'),))

    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(capability,),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)
    deps = AgentDependencies(prefix='agent')
    result = await agent.run('Add values', deps=deps)

    assert requests[0].instructions == 'Use arithmetic when needed.'
    assert requests[0].model_settings == {'temperature': 0, 'max_retries': 0}
    assert tool.context is not None
    assert tool.context.run.run_id == result.run_id
    assert tool.context.run.conversation_id == result.conversation_id
    assert tool.context.run.usage.request_count == 1
    assert result.usage.tool_calls == 1
    assert any(part.kind == 'tool_call' for message in result.messages for part in message.parts)
    assert any(part.kind == 'tool_return' for message in result.messages for part in message.parts)
    assert deps.events == ['before:add', 'agent:add', 'after:add']


async def test_agent_retry_policy_reaches_capability_tools_through_the_compiler() -> None:
    capability = BaseCapability(id='failing', contributions=CapabilityContributions(tools=(FailingTool(),)))

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        return ModelResponse(parts=(ToolCallPart('add', {'left': 1, 'right': 2}, 'call-1'),))

    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(capability,),
        policy=AgentRunPolicy(retries=AgentRetryPolicy(tools=0, tool_failures='raise')),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)

    with pytest.raises(ToolExecutionError, match='controlled failure'):
        await agent.run('Fail.', deps=AgentDependencies(prefix='raise'))


def test_extension_ids_collide_deterministically() -> None:
    tool = AddTool()
    duplicate_tools = BaseCapability(
        id='one',
        contributions=CapabilityContributions(tools=(tool, tool)),
    )
    toolset_owner = BaseCapability(
        id='one',
        contributions=CapabilityContributions(toolsets=(TrackingToolset(()),)),
    )
    unnamed_toolset = TrackingToolset(())
    unnamed_toolset.id = ''

    for capabilities, toolsets, message in (
        ((BaseCapability(id='same'), BaseCapability(id='same')), (), "Duplicate capability ID: 'same'"),
        ((BaseCapability(id=''),), (), 'Capability IDs must not be empty'),
        ((duplicate_tools,), (), "Duplicate tool ID 'add' from capability 'one' and capability 'one'"),
        (
            (toolset_owner,),
            (TrackingToolset(()),),
            "Duplicate toolset ID 'arithmetic' from capability 'one' and toolset 'arithmetic'",
        ),
        ((), (unnamed_toolset,), 'Toolset IDs must not be empty'),
    ):
        with pytest.raises(ExtensionCollisionError, match=message):
            adapt_agent_extensions(capabilities, toolsets)


async def test_a_listed_tool_stays_the_same_when_its_toolset_changes() -> None:
    context = build_upstream_context()
    replacement = PydanticAIToolsetAdapter(source=TrackingToolset((AddTool(),), replace_on_step=True))
    assert await replacement.for_run_step(context) is not replacement

    source = TrackingToolset((PinnedAddTool('old'),))
    pinned = PydanticAIToolsetAdapter(source=source)
    old_definitions = await pinned.get_tools(context)
    source.tools = (PinnedAddTool('new'),)
    new_definitions = await pinned.get_tools(context)
    old_copy = replace(old_definitions['calculate'], tool_def=new_definitions['calculate'].tool_def)
    old_result = await pinned.call_tool('calculate', {'left': 1, 'right': 2}, context, old_copy)
    new_result = await pinned.call_tool('calculate', {'left': 1, 'right': 2}, context, new_definitions['calculate'])
    assert old_result.return_value == 'old'
    assert new_result.return_value == 'new'


def test_toolset_descriptor_carries_class_approval_and_override() -> None:
    toolset = TrackingToolset(())
    assert toolset.build_descriptor(source='caller').approval is None

    declared = ToolApproval(required=True, reason='Approve arithmetic')
    toolset.approval = declared
    override = ToolApproval(required=False, reason='Application policy')

    assert toolset.build_descriptor(source='caller').approval == declared
    assert toolset.build_descriptor(source='caller', approval=override).approval == override
