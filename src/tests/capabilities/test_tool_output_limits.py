import base64
import re
from datetime import timedelta
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ToolReturnPart as PydanticToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill, ToolOutputLimits, Truncate

from ovid_core.adapters.pydantic_ai.integrations import adapt_integration_capability
from ovid_core.agents import AgentDefinition
from ovid_core.capabilities import BaseCapability, CapabilityContributions, OutputLimitBand, ToolOutputLimitsCapability
from ovid_core.messages import BinaryContent, ToolReturnPart
from ovid_core.routing import ModelRef
from ovid_core.runtime import RunResult
from ovid_core.tools import ToolResult
from tests.support.agent_helpers import create_agent_factory
from tests.support.tool_result_consumer import FixedResultTool


_FULL = '\n'.join(f'line {index}' for index in range(300))
_IMAGE = BinaryContent(data=base64.b64encode(b'\x89PNG\r\n\x1a\n'), media_type='image/png')


def _get_tool_return(message: ModelMessage) -> PydanticToolReturnPart:
    assert isinstance(message, ModelRequest)
    part = message.parts[0]
    assert isinstance(part, PydanticToolReturnPart)

    return part


async def test_spilled_tool_result_reaches_the_model_as_a_preview_and_reads_back_in_full(tmp_path: Path) -> None:
    returns: list[PydanticToolReturnPart] = []
    tool_names: list[list[str]] = []
    handles: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names.append([tool.name for tool in info.function_tools])
        if len(messages) == 1:
            return ModelResponse(parts=(ToolCallPart('report', {}, tool_call_id='call-1'),))
        returns.append(_get_tool_return(messages[-1]))
        if len(messages) == 3:
            handle = re.search(r'handle[^\w/]*([\w./-]+)', returns[0].model_response_str())
            assert handle is not None
            handles.append(handle.group(1))
            arguments = {'handle': handles[0], 'limit': 1000}
            return ModelResponse(parts=(ToolCallPart('read_tool_result', arguments, tool_call_id='call-2'),))

        return ModelResponse(parts=(TextPart('Done.'),))

    report = BaseCapability[None](
        id='report',
        contributions=CapabilityContributions(
            tools=(FixedResultTool(ToolResult(content=_FULL, metadata={'exit_code': 0}, files=(_IMAGE,))),),
        ),
    )
    limits = ToolOutputLimitsCapability[None](
        bands=(OutputLimitBand(over=100, action='truncate'),),
        per_tool={'report': (OutputLimitBand(over=1000, action='spill'),)},
        spill_dir=tmp_path / 'spill',
    )
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(report, limits),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)

    result = await agent.run('Report.', deps=None)

    spilled, read_back = returns
    stored = result.messages[2].parts[0]
    assert isinstance(result, RunResult)
    assert result.output == 'Done.'
    assert {'read_tool_result', 'grep_tool_result'} <= set(tool_names[0])
    assert _FULL not in spilled.model_response_str()
    assert 'line 150' not in spilled.model_response_str()
    metadata = {'exit_code': 0, 'overflow_handle': handles[0], 'overflow_bytes': len(_FULL)}
    assert spilled.metadata == metadata
    assert len(spilled.files) == 1
    assert all(f'line {index}' in read_back.model_response_str() for index in range(300))
    assert isinstance(stored, ToolReturnPart)
    assert 'line 150' not in str(stored.content)
    assert stored.metadata == metadata


def test_adapter_maps_bands_and_builds_a_local_file_store(tmp_path: Path) -> None:
    source = ToolOutputLimitsCapability[None](
        bands=(OutputLimitBand(over=60_000, action='spill'), OutputLimitBand(over=8_000, action='truncate')),
        per_tool={'bash': (OutputLimitBand(over=32_000, action='spill'),)},
        spill_dir=tmp_path,
        cleanup_after=timedelta(days=7),
    )

    adapted = adapt_integration_capability(source)

    assert isinstance(adapted, ToolOutputLimits)
    assert adapted.id == 'tool_output_limits'
    assert list(adapted.bands) == [
        Band(over=60_000, action=Spill(then=Truncate())),
        Band(over=8_000, action=Truncate()),
    ]
    assert {name: list(bands) for name, bands in adapted.per_tool.items()} == {
        'bash': [Band(over=32_000, action=Spill(then=Truncate()))]
    }
    assert adapted.store == LocalFileOverflowStore(base_dir=tmp_path, cleanup_after=timedelta(days=7))
