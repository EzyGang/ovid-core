import base64
import json
import re
from datetime import timedelta
from pathlib import Path

from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.messages import ToolReturnPart as PydanticToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai.integrations import adapt_integration_capability
from ovid_core.adapters.pydantic_ai.output_limits import ToolOutputLimitsAdapter
from ovid_core.agents import AgentDefinition
from ovid_core.artifacts import FileArtifactStore
from ovid_core.capabilities import BaseCapability, CapabilityContributions, OutputLimitBand, ToolOutputLimitsCapability
from ovid_core.messages import BinaryContent, ToolReturnPart
from ovid_core.read import ReadCapability
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, RunResult
from ovid_core.tools import ToolResult
from tests.support.agent_helpers import create_agent_factory
from tests.support.tool_result_consumer import FixedResultTool


_FULL = '\n'.join(f'line {index}' for index in range(1, 301))
_IMAGE = BinaryContent(data=base64.b64encode(b'\x89PNG\r\n\x1a\n'), media_type='image/png')


def _get_tool_return(message: ModelMessage) -> PydanticToolReturnPart:
    assert isinstance(message, ModelRequest)
    part = message.parts[0]
    assert isinstance(part, PydanticToolReturnPart)

    return part


def _create_limits(store: FileArtifactStore) -> ToolOutputLimitsCapability[None]:
    return ToolOutputLimitsCapability[None](
        bands=(OutputLimitBand(over=100, action='truncate'),),
        per_tool={'report': (OutputLimitBand(over=1000, action='spill', preview_chars=200),)},
        artifacts=store,
    )


async def test_a_spilled_result_names_its_artifact_and_read_returns_a_middle_window(tmp_path: Path) -> None:
    returns: list[PydanticToolReturnPart] = []
    tool_names: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool_names.append([tool.name for tool in info.function_tools])
        if len(messages) == 1:
            return ModelResponse(parts=(ToolCallPart('report', {}, tool_call_id='call-1'),))
        returns.append(_get_tool_return(messages[-1]))
        if len(messages) == 3:
            address = re.search(r'artifact://[0-9a-f]{16}', returns[0].model_response_str())
            assert address is not None
            arguments = {'path': address.group(), 'offset': 150, 'limit': 2}
            return ModelResponse(parts=(ToolCallPart('read', arguments, tool_call_id='call-2'),))

        return ModelResponse(parts=(TextPart('Done.'),))

    report = BaseCapability[None](
        id='report',
        contributions=CapabilityContributions(
            tools=(FixedResultTool(ToolResult(content=_FULL, metadata={'exit_code': 0}, files=(_IMAGE,))),),
        ),
    )
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(
            report,
            _create_limits(FileArtifactStore(tmp_path, keep_for=timedelta(days=7))),
            ReadCapability(),
        ),
    )
    agent = await create_agent_factory({'primary': FunctionModel(respond)}).build(definition)

    result = await agent.run('Report.', deps=None)

    spilled, read_back = returns
    stored = result.messages[2].parts[0]
    preview = spilled.model_response_str()
    assert isinstance(result, RunResult)
    assert result.output == 'Done.'
    assert not {'read_tool_result', 'grep_tool_result'} & set(tool_names[0])
    assert preview.startswith('[The tool output has 2,591 characters in 300 lines, which is too long.')
    assert "read(path='artifact://" in preview
    assert 'line 1\n' in preview
    assert 'line 300' in preview
    assert 'line 150' not in preview
    assert spilled.metadata == {'exit_code': 0}
    assert len(spilled.files) == 1
    assert 'line 150\nline 151\n' in read_back.model_response_str()
    assert 'omitted' not in read_back.model_response_str()
    assert isinstance(stored, ToolReturnPart)
    assert 'line 150' not in str(stored.content)


async def test_a_failed_write_truncates_and_structured_content_is_measured_as_indented_json(tmp_path: Path) -> None:
    root = tmp_path / 'file'
    root.write_text('not a folder')
    limits = _create_limits(FileArtifactStore(root, keep_for=timedelta(days=7)))
    conversation_id = ConversationId.new()

    spilled = await limits.limit_result(conversation_id, 'report', ToolResult(content=_FULL, metadata={'a': 1}))
    truncated = await limits.limit_result(conversation_id, 'other', ToolResult(content={'lines': list(range(40))}))
    small = await limits.limit_result(conversation_id, 'other', ToolResult(content={'lines': [1]}))

    assert spilled is not None
    assert spilled.metadata == {'a': 1}
    assert spilled.content == f'{_FULL[:500]}\n[... 1,591 characters omitted ...]\n{_FULL[-500:]}'
    assert truncated is not None
    indented = json.dumps({'lines': list(range(40))}, indent=2)
    assert truncated.content == f'{indented[:50]}\n[... {len(indented) - 100} characters omitted ...]\n{indented[-50:]}'
    assert small is None


async def test_a_spill_preview_keeps_a_text_shorter_than_the_preview_whole(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path, keep_for=timedelta(days=7))
    limits = ToolOutputLimitsCapability[None](bands=(OutputLimitBand(over=10, action='spill'),), artifacts=store)

    result = await limits.limit_result(ConversationId.new(), 'report', ToolResult(content='one\ntwo\nthree\n'))

    address = f'artifact://{next(tmp_path.glob("*/*.txt")).stem}'
    assert result is not None
    assert result.content == (
        '[The tool output has 14 characters in 3 lines, which is too long.\n'
        f'Ovid saved the full output as {address}.\n'
        f"Read a window of it with read(path='{address}', offset=1, limit=200).]\n"
        'one\ntwo\nthree\n'
    )


async def test_the_adapter_keeps_tool_search_results_and_reduces_other_results(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    limits = _create_limits(FileArtifactStore(tmp_path, keep_for=timedelta(days=7)))
    adapter = adapt_integration_capability(limits)
    context = mocker.Mock(conversation_id=str(ConversationId.new()))
    call = ToolCallPart('search_tools', {})
    search = ToolDefinition(name='search_tools', tool_kind='tool-search')
    plain = ToolDefinition(name='search_tools')

    kept = await adapter.after_tool_execute(context, call=call, tool_def=search, args={}, result='x' * 200)
    cut = await adapter.after_tool_execute(context, call=call, tool_def=plain, args={}, result='x' * 200)

    assert isinstance(adapter, ToolOutputLimitsAdapter)
    assert adapter.id == 'tool_output_limits'
    assert kept == 'x' * 200
    assert cut.return_value == f'{"x" * 50}\n[... 100 characters omitted ...]\n{"x" * 50}'
