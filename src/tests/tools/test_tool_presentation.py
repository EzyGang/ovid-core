import pytest

from ovid_core import ExtensionCollisionError
from ovid_core.adapters.pydantic_ai import PydanticAIToolsetAdapter
from ovid_core.tools import ToolGrammar, ToolPresentation
from tests.support.agent_consumer import AddTool, TrackingToolset
from tests.support.agent_helpers import build_upstream_context


async def test_effective_wire_name_and_text_fallback_are_advertised() -> None:
    tool = AddTool()
    tool.presentation = ToolPresentation(
        wire_name='edit',
        input_format='text',
        grammar=ToolGrammar(syntax='lark', definition='start: /.+/'),
    )
    adapter = PydanticAIToolsetAdapter(source=TrackingToolset((tool,)))

    definitions = await adapter.get_tools(build_upstream_context())

    assert tuple(definitions) == ('edit',)
    assert definitions['edit'].tool_def.name == 'edit'
    assert definitions['edit'].tool_def.parameters_json_schema == tool.args_type.model_json_schema()
    assert definitions['edit'].tool_def.metadata == {
        'ovid_approval': {'required': False, 'reason': None, 'metadata': {}},
        'ovid_effect': {'kind': 'external', 'replay': 'unsafe'},
        'ovid_input_format': 'text',
        'ovid_grammar': {'syntax': 'lark', 'definition': 'start: /.+/'},
    }


async def test_effective_wire_name_collisions_fail_before_advertisement() -> None:
    first = AddTool()
    second = AddTool()
    first.presentation = ToolPresentation(wire_name='edit')
    second.presentation = ToolPresentation(wire_name='edit')
    adapter = PydanticAIToolsetAdapter(source=TrackingToolset((first, second)))

    with pytest.raises(ExtensionCollisionError, match="Duplicate or empty effective tool name: 'edit'"):
        await adapter.get_tools(build_upstream_context())
