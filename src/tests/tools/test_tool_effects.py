import importlib
import inspect
import pkgutil
from dataclasses import dataclass, field
from typing import Any

import pytest
from mcp.types import ToolAnnotations
from pydantic import JsonValue
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai import Tool
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition

import ovid_core
from ovid_core import AgentDefinition
from ovid_core.adapters.pydantic_ai import resolve_effect, wrap_pydantic_ai_capability
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.routing import ModelRef
from ovid_core.tools import BaseTool, ToolEffect
from tests.support.agent_consumer import AddTool, AgentDependencies
from tests.support.agent_helpers import create_agent_factory


READ_SAFE = ToolEffect(kind='read', replay='safe')


class ReadAddTool(AddTool):
    effect = READ_SAFE


@dataclass
class EffectRecorder(AbstractCapability[AgentDependencies]):
    tool_defs: list[ToolDefinition] = field(default_factory=list)

    async def before_tool_execute(
        self,
        ctx: PydanticRunContext[AgentDependencies],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
    ) -> ValidatedToolArgs:
        del ctx, call
        self.tool_defs.append(tool_def)
        return args


def build_mcp_definition(annotations: JsonValue) -> ToolDefinition:
    return ToolDefinition(name='remote', metadata={'meta': None, 'annotations': annotations, 'task': False})


def echo_value(value: int) -> int:
    return value


def test_every_ovid_tool_descriptor_carries_its_effect() -> None:
    assert AddTool().build_descriptor(source='arithmetic').effect == ToolEffect(kind='external', replay='unsafe')
    assert ReadAddTool().build_descriptor(source='arithmetic').effect == READ_SAFE


async def test_capability_before_tool_execute_sees_ovid_effect() -> None:
    recorder = EffectRecorder()
    tools = BaseCapability[AgentDependencies](
        id='arithmetic', contributions=CapabilityContributions(tools=(ReadAddTool(),))
    )

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        if len(messages) > 1:
            return ModelResponse(parts=(TextPart('done'),))

        return ModelResponse(parts=(ToolCallPart('add', {'left': 2, 'right': 3}, 'call-1'),))

    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(tools, wrap_pydantic_ai_capability(recorder)),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)
    await agent.run('Add values', deps=AgentDependencies(prefix='agent'))

    [tool_def] = recorder.tool_defs
    assert tool_def.metadata is not None
    assert tool_def.metadata['ovid_effect'] == {'kind': 'read', 'replay': 'safe'}
    assert resolve_effect(tool_def) == READ_SAFE


@pytest.mark.parametrize(
    ('tool_def', 'expected'),
    (
        pytest.param(Tool(echo_value).tool_def, ToolEffect(), id='plain-function-tool'),
        pytest.param(
            build_mcp_definition(ToolAnnotations(readOnlyHint=True, idempotentHint=True).model_dump(by_alias=True)),
            READ_SAFE,
            id='mcp-read-only-idempotent',
        ),
        pytest.param(
            build_mcp_definition(ToolAnnotations(readOnlyHint=True).model_dump(by_alias=True)),
            ToolEffect(kind='read', replay='unsafe'),
            id='mcp-read-only',
        ),
        pytest.param(
            build_mcp_definition(ToolAnnotations().model_dump(by_alias=True)), ToolEffect(), id='mcp-no-hints'
        ),
        pytest.param(build_mcp_definition(None), ToolEffect(), id='mcp-no-annotations'),
        pytest.param(
            ToolDefinition(
                name='declared',
                metadata={'ovid_effect': {'kind': 'workspace_write', 'replay': 'safe'}, 'annotations': None},
            ),
            ToolEffect(kind='workspace_write', replay='safe'),
            id='ovid-effect',
        ),
    ),
)
def test_resolve_effect_reads_ovid_mcp_and_default_effects(tool_def: ToolDefinition, expected: ToolEffect) -> None:
    assert resolve_effect(tool_def) == expected


@pytest.mark.parametrize(
    'declared',
    (
        'read',
        {'kind': 'read'},
        {'kind': 'delete', 'replay': 'safe'},
        {'kind': 'read', 'replay': True},
        {'kind': 'read', 'replay': 'safe', 'extra': 1},
    ),
)
def test_resolve_effect_ignores_invalid_ovid_effect(declared: JsonValue) -> None:
    tool_def = ToolDefinition(
        name='invalid',
        metadata={'ovid_effect': declared, 'annotations': {'readOnlyHint': True, 'idempotentHint': True}},
    )

    assert resolve_effect(tool_def) == ToolEffect()


@pytest.mark.parametrize(
    'annotations',
    (
        'read-only',
        {'readOnlyHint': 'true', 'idempotentHint': True},
        {'readOnlyHint': 1, 'idempotentHint': True},
        {'readOnlyHint': True, 'idempotentHint': 'yes'},
    ),
)
def test_resolve_effect_ignores_wrongly_typed_annotations(annotations: JsonValue) -> None:
    assert resolve_effect(build_mcp_definition(annotations)) == ToolEffect()


def collect_concrete_ovid_tools(tool_type: type[BaseTool[Any, Any, Any]]) -> dict[str, ToolEffect]:
    found: dict[str, ToolEffect] = {}
    for subclass in tool_type.__subclasses__():
        found |= collect_concrete_ovid_tools(subclass)
        if subclass.__module__.startswith('ovid_core.') and not inspect.isabstract(subclass):
            found[subclass.id] = subclass.effect

    return found


def test_every_concrete_ovid_core_tool_declares_its_effect() -> None:
    for module in pkgutil.walk_packages(ovid_core.__path__, 'ovid_core.'):
        importlib.import_module(module.name)

    assert collect_concrete_ovid_tools(BaseTool) == {
        'read': READ_SAFE,
        'ask_user': READ_SAFE,
        'relay_send': ToolEffect(kind='external', replay='unsafe'),
        'relay_wait': ToolEffect(kind='external', replay='unsafe'),
        'relay_pending': ToolEffect(kind='external', replay='unsafe'),
        'relay_contacts': READ_SAFE,
        'todo': ToolEffect(kind='workspace_write', replay='safe'),
        'task': ToolEffect(kind='external', replay='unsafe'),
        'task_status': READ_SAFE,
        'task_collect': READ_SAFE,
        'task_cancel': ToolEffect(kind='external', replay='safe'),
        'list_mcp_resources': READ_SAFE,
        'list_mcp_resource_templates': READ_SAFE,
        'read_mcp_resource': READ_SAFE,
    }
