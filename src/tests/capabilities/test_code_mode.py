import os
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic_ai.messages import ToolCallPart

from ovid_core.artifacts import FileArtifactStore
from ovid_core.capabilities import (
    BaseCapability,
    CapabilityContributions,
    CodeModeCapabilityConfig,
    OutputLimitBand,
    ToolOutputLimitsCapability,
)
from ovid_core.hooks import Deny
from ovid_core.mcp import MCPServerConfig, MCPStdioTransportConfig, create_mcp_capability
from ovid_core.runtime.events import CapabilityEvent
from tests.support.code_mode_consumer import (
    LookupTool,
    PromptTool,
    ShapedLookupTool,
    WriteTool,
    call_code,
    list_monty_children,
    run_code_mode,
)
from tests.support.hook_consumer import DecisionHook, EnqueueHook


_MCP_SERVER = Path(__file__).parents[1] / 'mcp' / 'mcp_server.py'
_GATHER = 'import asyncio\nawait asyncio.gather(*[lookup(key=str(i)) for i in range(10)])'


async def test_a_tool_is_direct_and_scriptable_and_a_gather_of_ten_returns_one_result() -> None:
    lookup = LookupTool()

    run = await run_code_mode(
        [[ToolCallPart('lookup', {'key': 'direct'}, tool_call_id='d1'), call_code(_GATHER)]],
        tools=(lookup, PromptTool(), WriteTool()),
    )

    returns = run.get_returns(1)
    tools = [tool.name for tool in run.infos[0].function_tools]
    catalog = run.infos[0].instructions or ''
    assert tools == ['lookup', 'prompt_user', 'write_note', 'run_code']
    assert 'async def lookup(*, key: str, options: dict[str, list[int]] = {}) -> Any:' in catalog
    assert 'prompt_user' not in catalog
    assert 'write_note' not in catalog
    assert returns['d1'].content == 'value of direct'
    assert returns['rc1'].content == [f'value of {index}' for index in range(10)]
    assert returns['rc1'].metadata == {
        'ovid_code_calls': [
            {
                'tool_call_id': f'rc1__{index + 1}',
                'tool_name': 'lookup',
                'arguments': {'key': str(index)},
                'outcome': 'succeeded',
                'error': None,
            }
            for index in range(10)
        ]
    }
    assert lookup.script_calls[:11] == [('d1', False), *((f'rc1__{index}', True) for index in range(1, 11))]


@pytest.mark.skipif(os.name != 'posix', reason='The process check uses the POSIX ps command')
async def test_monty_workers_run_during_a_script_and_end_with_the_run() -> None:
    run = await run_code_mode([[call_code("await lookup(key='workers')")]], tools=(LookupTool(),))

    assert run.get_returns(1)['rc1'].content >= 1
    assert list_monty_children() == []


async def test_a_script_result_type_shapes_the_catalog_and_the_script_value_but_not_the_direct_result() -> None:
    run = await run_code_mode(
        [[ToolCallPart('shaped_lookup', {'key': 'a'}, tool_call_id='d1'), call_code("await shaped_lookup(key='a')")]],
        tools=(ShapedLookupTool(),),
    )

    returns = run.get_returns(1)
    catalog = run.infos[0].instructions or ''
    assert 'class LookupMatch(TypedDict):\n    line: int\n    text: str' in catalog
    assert 'class LookupResult(TypedDict):\n    key: str\n    matches: list[LookupMatch]' in catalog
    assert 'async def shaped_lookup(*, key: str, options: dict[str, list[int]] = {}) -> LookupResult:' in catalog
    assert returns['d1'].content == 'value of a'
    assert returns['rc1'].content == {'key': 'a', 'matches': [{'line': 1, 'text': 'value of a'}]}


async def test_a_denied_nested_call_fails_only_that_call_and_events_follow_each_call() -> None:
    hook = DecisionHook(None, None, Deny(message='blocked'))
    code = '\n'.join(
        (
            "first = await lookup(key='a')",
            'try:',
            "    await lookup(key='b')",
            'except Exception as error:',
            '    second = str(error)',
            "[first, second, await lookup(key='" + 'x' * 2_500 + "', options={'a': [1]})]",
        )
    )

    run = await run_code_mode([[call_code(code)]], tools=(LookupTool(),), hooks=(hook,))

    result = run.get_returns(1)['rc1']
    events = [event for event in run.events if isinstance(event, CapabilityEvent)]
    calls = result.metadata['ovid_code_calls']
    assert result.content[:2] == ['value of a', "Tool 'lookup' call denied: blocked"]
    assert [(call['outcome'], call['error']) for call in calls] == [
        ('succeeded', None),
        ('denied', 'blocked'),
        ('succeeded', None),
    ]
    assert calls[2]['arguments'] == {'key': 'x' * 2_000, 'options': {'a': [1]}}
    assert {(event.event, event.tool_call_id, event.tool_name, event.capability_id) for event in events} == {
        ('code_mode.call', 'rc1', 'run_code', 'code_mode')
    }
    assert [(event.payload['nested_tool_call_id'], event.payload['state']) for event in events] == [
        ('rc1__1', 'started'),
        ('rc1__1', 'succeeded'),
        ('rc1__2', 'started'),
        ('rc1__2', 'denied'),
        ('rc1__3', 'started'),
        ('rc1__3', 'succeeded'),
    ]
    assert events[3].payload == {
        'nested_tool_call_id': 'rc1__2',
        'tool_name': 'lookup',
        'state': 'denied',
        'error': 'blocked',
    }


async def test_a_failed_script_lists_the_calls_made_before_the_failure() -> None:
    failing = "await lookup(key='a')\ntry:\n    await lookup(key='boom')\nexcept Exception:\n    pass\n1 / 0"
    limited = "await lookup(key='a')\nawait lookup(key='b')\nawait lookup(key='c')"

    run = await run_code_mode(
        [[call_code(failing)], [call_code(limited, 'rc2')], [call_code('1 / 0', 'rc3')]],
        tools=(LookupTool(),),
        config=CodeModeCapabilityConfig(max_tool_calls=2),
    )

    failed = run.get_returns(1)['rc1'].model_response_str(wrap_if_error=False)
    over_limit = run.get_returns(2)['rc2'].model_response_str(wrap_if_error=False)
    plain = run.get_returns(3)['rc3'].model_response_str(wrap_if_error=False)
    assert failed.endswith('Tool calls made before the failure:\n- lookup: succeeded\n- lookup: failed')
    assert 'ZeroDivisionError' in failed
    assert 'nested tool calls started before execution stopped' in over_limit
    assert 'Tool calls made before the failure' not in over_limit
    assert 'Tool calls made before the failure' not in plain


async def test_a_failed_tool_and_a_timeout_report_the_started_calls_once() -> None:
    spinning = "await lookup(key='a')\nwhile True:\n    pass"

    run = await run_code_mode(
        [[call_code("await lookup(key='boom')")], [call_code(spinning, 'rc2')]],
        tools=(LookupTool(),),
        config=CodeModeCapabilityConfig(max_duration_seconds=0.5),
    )

    failed = run.get_returns(1)['rc1']
    timed_out = run.get_returns(2)['rc2'].model_response_str(wrap_if_error=False)
    assert failed.outcome == 'failed'
    assert failed.model_response_str(wrap_if_error=False) == (
        "Tool 'lookup' failed: ValueError: lookup broke\n\nTool calls made before the failure:\n- lookup: failed"
    )
    assert 'nested tool calls started before execution stopped' in timed_out
    assert 'Tool calls made before the failure' not in timed_out


async def test_a_long_script_result_spills_and_nested_results_stay_whole(tmp_path: Path) -> None:
    limits = ToolOutputLimitsCapability[None](
        bands=(OutputLimitBand(over=1_000, action='spill', preview_chars=200),),
        artifacts=FileArtifactStore(tmp_path, keep_for=timedelta(days=7)),
    )
    code = "text = await lookup(key='" + 'y' * 5_000 + "')\nlen(text) * 'z' * 40"

    run = await run_code_mode([[call_code(code)]], tools=(LookupTool(),), capabilities=(limits,))

    result = run.get_returns(1)['rc1']
    assert result.model_response_str().startswith('[The tool output has 200,')
    assert 'artifact://' in result.model_response_str()
    assert result.metadata['ovid_code_calls'][0]['outcome'] == 'succeeded'


async def test_an_mcp_code_tool_is_only_callable_from_a_script() -> None:
    server = await create_mcp_capability(
        MCPServerConfig(
            id='test-mcp',
            transport=MCPStdioTransportConfig(command=sys.executable, args=(str(_MCP_SERVER),)),
            include_tools=('excluded',),
            exposure='code',
        )
    )

    run = await run_code_mode([[call_code('await excluded()')]], capabilities=(server,))

    assert [tool.name for tool in run.infos[0].function_tools] == ['run_code']
    assert 'def excluded() ->' in (run.infos[0].instructions or '')
    assert run.get_returns(1)['rc1'].content is True


async def test_a_loaded_capability_appends_its_tools_to_the_catalog_and_keeps_the_instructions() -> None:
    hook = EnqueueHook[None]('lookups note')
    lookups = BaseCapability[None](
        id='lookups',
        description='Lookup tools.',
        defer_loading=True,
        contributions=CapabilityContributions(tools=(LookupTool(),), agent_hooks=(hook,)),
    )

    run = await run_code_mode(
        [[ToolCallPart('load_capability', {'id': 'lookups'}, tool_call_id='l1')], [call_code("await lookup(key='a')")]],
        capabilities=(lookups,),
    )

    assert [tool.name for tool in run.infos[0].function_tools] == ['load_capability', 'run_code']
    assert [tool.name for tool in run.infos[1].function_tools] == ['load_capability', 'lookup', 'run_code']
    assert run.infos[0].instructions == run.infos[1].instructions
    assert 'async def lookup(' in str(run.requests[1][-1])
    assert run.get_returns(2)['rc1'].content == 'value of a'
    assert 'lookups note' not in str(run.requests[1])
    assert str(run.requests[2][-1]).count('lookups note') == 2


async def test_an_agent_hook_of_a_capability_without_tools_can_enqueue_from_a_nested_call() -> None:
    hook = EnqueueHook[None]('nested note')
    plugin = BaseCapability[None](id='plugin', contributions=CapabilityContributions(agent_hooks=(hook,)))

    run = await run_code_mode([[call_code("await lookup(key='a')")]], capabilities=(plugin,), tools=(LookupTool(),))

    assert len(hook.enqueue_ids) == 2
    assert None not in hook.enqueue_ids
    assert str(run.requests[1][-1]).count('nested note') == 2
