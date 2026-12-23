import sys
from pathlib import Path

import pytest

from ovid_core.capabilities import CodeModeCapabilityConfig
from ovid_core.hooks import RequireApproval
from ovid_core.mcp import MCPServerConfig, MCPStdioTransportConfig, create_mcp_capability
from ovid_core.tools import ToolEffect
from tests.support.code_mode_consumer import LookupTool, call_code, run_code_mode
from tests.support.hook_consumer import DecisionHook


_MCP_SERVER = Path(__file__).parents[1] / 'mcp' / 'mcp_server.py'


class ApiNamedTool(LookupTool):
    id = 'api'
    description = 'Look up one key of an API.'


@pytest.mark.parametrize(
    'config', [CodeModeCapabilityConfig(), CodeModeCapabilityConfig(tools='no_approval')], ids=lambda item: item.tools
)
async def test_an_mcp_code_tool_is_only_callable_from_a_script_that_can_look_it_up(
    config: CodeModeCapabilityConfig,
) -> None:
    server = await create_mcp_capability(
        MCPServerConfig(
            id='test-mcp',
            transport=MCPStdioTransportConfig(command=sys.executable, args=(str(_MCP_SERVER),)),
            include_tools=('excluded',),
            exposure='code',
        )
    )

    code = '\n'.join(
        (
            "found = [api(name='excluded'), excluded()]",
            'try:',
            '    excluded()',
            'except Exception as error:',
            '    found.append(str(error))',
            'found',
        )
    )
    hook = DecisionHook(None, None, None, RequireApproval())

    run = await run_code_mode([[call_code(code)]], capabilities=(server,), hooks=(hook,), config=config)

    catalog = run.infos[0].instructions or ''
    text, value, refusal = run.get_returns(1)['rc1'].content
    assert [tool.name for tool in run.infos[0].function_tools] == ['run_code']
    assert '`test-mcp`: excluded' in catalog
    assert 'Tool excluded by the client configuration.' not in catalog
    assert '\ndef excluded() ->' in f'\n{text}'
    assert 'Tool excluded by the client configuration.' in text
    assert value is True
    assert refusal == '`excluded` needs the approval of the user, and a script cannot ask for it.'


async def test_a_script_catches_the_error_for_an_unknown_function_name() -> None:
    code = "try:\n    api(name='missing')\nexcept Exception as error:\n    message = str(error)\nmessage"

    run = await run_code_mode([[call_code(code)]], tools=(LookupTool(),))

    result = run.get_returns(1)['rc1']
    assert "'missing'" in result.content
    assert 'lookup' in result.content
    assert [(call['tool_name'], call['outcome']) for call in result.metadata['ovid_code_calls']] == [('api', 'failed')]


async def test_a_hook_sees_the_effect_of_run_code_and_of_each_function_that_the_script_calls() -> None:
    hook = DecisionHook[None]()
    code = "[api(name='lookup'), await lookup(key='a')]"

    await run_code_mode([[call_code(code)]], tools=(LookupTool(),), hooks=(hook,))

    read = ToolEffect(kind='read', replay='safe')
    assert [(call.tool_name, call.source, call.effect) for call in hook.calls] == [
        ('run_code', 'external', ToolEffect()),
        ('api', 'external', read),
        ('lookup', 'ovid', read),
    ]


async def test_a_wrong_argument_gives_a_type_error_and_a_correct_call_needs_no_lookup() -> None:
    lookup = LookupTool()

    run = await run_code_mode(
        [[call_code("await lookup(wrong='a')")], [call_code("await lookup(key='a')", 'rc2')]], tools=(lookup,)
    )

    assert 'Type error in code' in run.get_returns(1)['rc1'].model_response_str()
    assert run.get_returns(2)['rc2'].content == 'value of a'
    assert lookup.script_calls == [('rc2__1', True)]


async def test_a_tool_named_api_keeps_its_name_and_the_lookup_function_gets_another_name() -> None:
    run = await run_code_mode([[call_code("[await api(key='a'), api2(name='api')]")]], tools=(ApiNamedTool(),))

    value, text = run.get_returns(1)['rc1'].content
    assert [tool.name for tool in run.infos[0].function_tools] == ['api', 'run_code']
    assert "api2(name='<function>')" in (run.infos[0].instructions or '')
    assert value == 'value of a'
    assert 'Look up one key of an API.' in text
