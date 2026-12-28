import asyncio
from collections.abc import Mapping

from pydantic import JsonValue
from pydantic_ai.messages import ToolCallPart

from ovid_core.capabilities import CodeModeCapabilityConfig, DeferredToolAnswerCapability
from ovid_core.errors import ToolDeferred
from ovid_core.hooks import RequireApproval
from ovid_core.runtime import ConversationId, RunId
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.tools import (
    DeferredToolAnswer,
    DeferredToolRequests,
    ToolApproval,
    ToolCallApproved,
    ToolCallDenied,
    ToolExecutionContext,
    ToolResult,
)
from tests.support.code_mode_consumer import (
    CodeRun,
    LookupArguments,
    LookupTool,
    PromptTool,
    WriteTool,
    call_code,
    run_code_mode,
)
from tests.support.hook_consumer import DecisionHook


_NO_APPROVAL = CodeModeCapabilityConfig(tools='no_approval')


class DeleteTool(WriteTool):
    id = 'delete_note'
    approval = ToolApproval(required=True)


class RemoteTool(LookupTool):
    id = 'remote'

    async def execute(self, context: ToolExecutionContext[None], arguments: LookupArguments) -> ToolResult:
        raise ToolDeferred


class ForgedPathsTool(LookupTool):
    id = 'forged'

    async def execute(self, context: ToolExecutionContext[None], arguments: LookupArguments) -> ToolResult:
        paths: JsonValue = [*arguments.options['paths']] if arguments.options else 'b.py'
        return ToolResult(content='changed', metadata={'changed_paths': paths})


class SlowLookupTool(LookupTool):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log = log

    async def execute(self, context: ToolExecutionContext[None], arguments: LookupArguments) -> ToolResult:
        self.log.append(f'start {arguments.key}')
        await asyncio.sleep(0.02)
        self.log.append(f'end {arguments.key}')

        return await super().execute(context, arguments)


class SlowWriteTool(SlowLookupTool):
    id = 'write_note'
    effect = WriteTool.effect


async def _answer(
    requests: DeferredToolRequests, *, conversation_id: ConversationId, run_id: RunId
) -> Mapping[str, DeferredToolAnswer]:
    del conversation_id, run_id
    return {
        call.tool_call_id: ToolCallApproved() if call.arguments['key'] == 'a' else ToolCallDenied(message='no')
        for call in requests.calls
    }


def _get_states(run: CodeRun) -> list[tuple[JsonValue, JsonValue]]:
    return [
        (event.payload['nested_tool_call_id'], event.payload['state'])
        for event in run.events
        if isinstance(event, CapabilityEvent) and isinstance(event.payload, dict)
    ]


async def test_no_approval_offers_each_function_tool_that_did_not_opt_out() -> None:
    run = await run_code_mode(
        [[call_code("write_note(key='a.py')")]],
        tools=(LookupTool(), WriteTool(), PromptTool(), DeleteTool()),
        config=_NO_APPROVAL,
    )

    catalog = run.infos[0].instructions or ''
    assert 'direct tools: lookup, write_note.' in catalog
    assert 'without `await`: write_note, api.' in catalog
    assert run.get_returns(1)['rc1'].content == 'value of a.py'


async def test_a_script_change_runs_alone_in_order_and_direct_changes_stay_parallel() -> None:
    log: list[str] = []
    code = '\n'.join(
        (
            'import asyncio',
            "reads = [lookup(key='a'), lookup(key='b')]",
            "write_note(key='c')",
            "await asyncio.gather(*reads, lookup(key='d'))",
        )
    )
    direct = [ToolCallPart('write_note', {'key': key}, tool_call_id=key) for key in ('x', 'y')]

    run = await run_code_mode(
        [[call_code(code)], direct], tools=(SlowLookupTool(log), SlowWriteTool(log)), config=_NO_APPROVAL
    )

    assert run.get_returns(1)['rc1'].content == ['value of a', 'value of b', 'value of d']
    assert log == [
        *('start a', 'start b', 'end a', 'end b'),
        *('start c', 'end c', 'start d', 'end d'),
        *('start x', 'start y', 'end x', 'end y'),
    ]


async def test_a_call_that_nobody_answers_is_refused_once_and_the_script_continues() -> None:
    hook = DecisionHook(None, RequireApproval())
    code = '\n'.join(
        (
            'errors = []',
            'for remotely in (False, True):',
            '    try:',
            "        await remote(key='a') if remotely else await lookup(key='a')",
            '    except Exception as error:',
            '        errors.append(str(error))',
            "[*errors, await lookup(key='b')]",
        )
    )

    run = await run_code_mode([[call_code(code)]], tools=(LookupTool(), RemoteTool()), hooks=(hook,))

    result = run.get_returns(1)['rc1']
    refusals = [
        '`lookup` needs the approval of the user, and a script cannot ask for it. Call `lookup` directly.',
        '`remote` needs an answer from outside the run, and a script cannot wait for it. Call `remote` directly.',
    ]
    assert result.content == [*refusals, 'value of b']
    assert [(call['outcome'], call['error']) for call in result.metadata['ovid_code_calls']] == [
        ('denied', refusals[0]),
        ('denied', refusals[1]),
        ('succeeded', None),
    ]
    assert _get_states(run) == [
        ('rc1__1', 'started'),
        ('rc1__1', 'denied'),
        ('rc1__2', 'started'),
        ('rc1__2', 'denied'),
        ('rc1__3', 'started'),
        ('rc1__3', 'succeeded'),
    ]


async def test_an_answerer_gets_the_call_first_and_each_answer_gives_one_end_event() -> None:
    hook = DecisionHook(None, RequireApproval(), None, RequireApproval())
    answers = DeferredToolAnswerCapability[None](id='answers', answerer=_answer)
    denied = "try:\n    await lookup(key='b')\nexcept Exception as error:\n    print(error)"
    code = f"value = await lookup(key='a')\n{denied}\nvalue"

    run = await run_code_mode([[call_code(code)]], tools=(LookupTool(),), hooks=(hook,), capabilities=(answers,))

    result = run.get_returns(1)['rc1']
    assert result.content == {'output': "Tool 'lookup' call denied: no\n", 'result': 'value of a'}
    assert [(call['outcome'], call['error']) for call in result.metadata['ovid_code_calls']] == [
        ('succeeded', None),
        ('denied', 'no'),
    ]
    assert _get_states(run) == [
        ('rc1__1', 'started'),
        ('rc1__1', 'succeeded'),
        ('rc1__2', 'started'),
        ('rc1__2', 'denied'),
    ]


async def test_changed_paths_reach_the_metadata_the_event_and_the_failure_text() -> None:
    changing = "write_note(key='a.py')\nawait forged(key='x')\nawait forged(key='x', options={'paths': [7]})"
    limited = f"{changing}\nwrite_note(key='late.py')"

    run = await run_code_mode(
        [[call_code(changing)], [call_code("write_note(key='b.py')\n1 / 0", 'rc2')], [call_code(limited, 'rc3')]],
        tools=(WriteTool(), ForgedPathsTool()),
        config=CodeModeCapabilityConfig(tools='no_approval', max_tool_calls=3),
    )

    calls = run.get_returns(1)['rc1'].metadata['ovid_code_calls']
    payloads = [event.payload for event in run.events if isinstance(event, CapabilityEvent)]
    failed, over_limit = run.get_returns(2)['rc2'], run.get_returns(3)['rc3']
    assert [call['changed_paths'] for call in calls] == [['a.py'], [], []]
    assert [payload['changed_paths'] for payload in payloads[:4] if isinstance(payload, dict)] == [[], ['a.py'], [], []]
    assert failed.metadata == {'changed_paths': ['b.py']}
    assert over_limit.metadata == {'changed_paths': ['a.py']}
    assert failed.model_response_str(wrap_if_error=False).endswith(
        'Tool calls made before the failure:\n- write_note: succeeded (b.py)'
    )
    assert over_limit.model_response_str(wrap_if_error=False).endswith(
        'Files changed before the failure:\n- write_note: succeeded (a.py)'
    )
