import pytest

from ovid_core import AgentDefinition, AgentFactory, ExtensionCollisionError
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.routing import ModelRef
from ovid_core.testing import ScriptedModel
from ovid_core.tools import ToolApproval
from tests.support.agent_consumer import AddTool, AgentDependencies, ConsumerToolset, RecordingHook


def _create_factory(model: ScriptedModel) -> AgentFactory:
    config = OvidConfig(models={'primary': ModelConfig(provider='test', model='scripted')})
    return AgentFactory(config=config, model_factory=model)


def _build_definition(
    *capabilities: BaseCapability[AgentDependencies], toolset_tools: tuple[AddTool, ...] = ()
) -> AgentDefinition[AgentDependencies, str]:
    return AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=capabilities,
        tools=(AddTool(),),
        toolsets=(ConsumerToolset(toolset_tools),),
        tool_approval=ToolApproval(reason='Application policy'),
        hooks=(RecordingHook(),),
    )


async def test_a_tool_of_the_definition_runs_and_is_a_part_of_the_context_and_the_diagnostics() -> None:
    factory = _create_factory(ScriptedModel(('add', {'left': 1, 'right': 2}), 'done'))
    deps = AgentDependencies(prefix='run')

    prepared = await factory.prepare(_build_definition())
    prepared = factory.extend_prepared(prepared, (BaseCapability(id='late'),))
    agent = factory.build_prepared(prepared)
    result = await agent.run('Add.', deps=deps)

    assert deps.events == ['before:add', 'run:add', 'after:add']
    assert 'content=3' in str(result.messages)
    [tool] = prepared.context.tools
    assert (tool.id, tool.source, tool.approval.reason) == ('add', 'caller', 'Application policy')
    assert ('tool', 'add', 'caller') in [
        (extension.kind, extension.id, extension.source) for extension in agent.diagnostics.extensions
    ]


async def test_a_tool_of_the_definition_cannot_hide_a_tool_of_a_capability_or_a_toolset() -> None:
    factory = _create_factory(ScriptedModel('done'))
    capability = BaseCapability[AgentDependencies](
        id='arithmetic', contributions=CapabilityContributions(tools=(AddTool(),))
    )

    with pytest.raises(ExtensionCollisionError, match="'add' from capability 'arithmetic' and the agent definition"):
        await factory.build(_build_definition(capability))
    agent = await factory.build(_build_definition(toolset_tools=(AddTool(),)))
    with pytest.raises(ExtensionCollisionError, match="toolset 'agent_definition' and toolset 'consumer'"):
        await agent.run('Add.', deps=AgentDependencies(prefix='run'))
