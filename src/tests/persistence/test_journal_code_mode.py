import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import UTC, datetime

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.exceptions import ApprovalRequired
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset
from pydantic_ai_harness.code_mode import CodeModeToolset

from ovid_core.adapters.pydantic_ai import wrap_pydantic_ai_capability
from ovid_core.adapters.pydantic_ai._code_mode import current_code_parent
from ovid_core.capabilities import DeferredToolAnswerCapability
from ovid_core.journal import (
    ConversationJournal,
    JournalEntry,
    RunStartedEntry,
    StepCommittedEntry,
    ToolIntentEntry,
    ToolSettledEntry,
    ToolSettledOutcome,
    ToolSettledStatus,
)
from ovid_core.messages import AgentMessage, ToolReturnPart, UserPromptPart
from ovid_core.messages import ToolCallPart as OvidToolCallPart
from ovid_core.persistence import RunJournal
from ovid_core.recovery import close_orphaned_tool_calls, format_unknown_effect_text
from ovid_core.runtime import ConversationId, RunId
from ovid_core.tools import DeferredToolAnswer, DeferredToolRequests, ToolCallApproved, ToolEffect
from ovid_core.usage import RequestUsage
from tests.support.agent_helpers import create_agent_factory
from tests.support.integration_consumer import build_integration_definition
from tests.support.journal_consumer import TranscriptStore


_CONVERSATION_ID = ConversationId.new()
_RUN_ID = RunId.new()
_AT = datetime(2026, 1, 1, tzinfo=UTC)


def look(ctx: RunContext[None], value: int) -> int:
    if value == 2 and not ctx.tool_call_approved:
        raise ApprovalRequired
    return value


class ScriptCapability(AbstractCapability[None]):
    def get_toolset(self) -> AbstractToolset[None]:
        return CodeModeToolset(wrapped=FunctionToolset([look]))

    async def wrap_tool_execute[Result](
        self,
        ctx: RunContext[None],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        handler: Callable[[ValidatedToolArgs], Awaitable[Result]],
    ) -> Result:
        if call.tool_name != 'run_code':
            return await handler(args)

        token = current_code_parent.set(call.tool_call_id)
        try:
            return await handler(args)
        finally:
            current_code_parent.reset(token)


async def approve(
    requests: DeferredToolRequests,
    *,
    conversation_id: ConversationId,
    run_id: RunId,
) -> Mapping[str, DeferredToolAnswer]:
    del conversation_id, run_id
    return {call.tool_call_id: ToolCallApproved() for call in requests.calls}


async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    del info
    if any(isinstance(message, ModelResponse) for message in messages):
        yield 'done'
        return
    code = 'first = await look(value=1)\nsecond = await look(value=2)\nfirst + second'
    yield {0: DeltaToolCall(name='run_code', json_args=json.dumps({'code': code}), tool_call_id='rc1')}


def _build_nested(
    tool_call_id: str,
    settled: tuple[ToolSettledStatus, ToolSettledOutcome | None] | None,
) -> tuple[JournalEntry, ...]:
    intent = ToolIntentEntry(
        run_id=_RUN_ID,
        tool_call_id=tool_call_id,
        tool_name=f'look_{tool_call_id}',
        arguments={},
        effect=ToolEffect(kind='read', replay='safe'),
        parent_tool_call_id='rc1',
        started_at=_AT,
    )
    if settled is None:
        return (intent,)

    status, outcome = settled
    return intent, ToolSettledEntry(
        run_id=_RUN_ID, tool_call_id=tool_call_id, status=status, outcome=outcome, ended_at=_AT
    )


async def test_each_script_call_gets_an_intent_and_a_settle_entry_with_its_parent() -> None:
    store = TranscriptStore()
    capabilities = (
        wrap_pydantic_ai_capability(ScriptCapability()),
        DeferredToolAnswerCapability[None](id='answers', answerer=approve),
    )
    factory = create_agent_factory({'primary': FunctionModel(stream_function=stream)})
    agent = await factory.build(build_integration_definition(capabilities))
    journal = RunJournal(store=store, conversation_id=_CONVERSATION_ID)

    async with agent.stream('Go.', deps=None, conversation_id=_CONVERSATION_ID, journal=journal) as run:
        async for _ in run:
            pass

    calls = (await store.load_journal(_CONVERSATION_ID)).tool_calls
    assert [(call.tool_call_id, call.tool_name, call.parent_tool_call_id, call.status) for call in calls] == [
        ('rc1', 'run_code', None, 'completed'),
        ('rc1__1', 'look', 'rc1', 'completed'),
        ('rc1__2', 'look', 'rc1', 'completed'),
        ('rc1__2', 'look', 'rc1', 'completed'),
    ]
    assert store.events.count('tool_intent') == store.events.count('tool_settled') == 4


def test_interrupted_script_lists_its_calls_in_start_order_with_their_state() -> None:
    stored_intent = {
        'kind': 'tool_intent',
        'run_id': str(_RUN_ID),
        'tool_call_id': 'rc1',
        'tool_name': 'run_code',
        'arguments': {'code': 'pass'},
        'effect': {'kind': 'external', 'replay': 'unsafe'},
        'started_at': _AT.isoformat(),
    }
    messages = (
        AgentMessage(role='request', parts=(UserPromptPart(content='Go.'),), run_id=_RUN_ID),
        AgentMessage(
            role='response',
            parts=(OvidToolCallPart(tool_name='run_code', tool_call_id='rc1'),),
            run_id=_RUN_ID,
            request_usage=RequestUsage(),
        ),
    )
    entries = (
        RunStartedEntry(run_id=_RUN_ID, at=_AT),
        ToolIntentEntry.model_validate(stored_intent),
        *_build_nested('rc1__1', ('completed', 'success')),
        *_build_nested('rc1__2', ('failed', 'retried')),
        *_build_nested('rc1__3', ('deferred', None)),
        *_build_nested('rc1__3', None),
        *_build_nested('rc1__4', None),
    )

    journal = ConversationJournal.from_entries(messages, entries)
    closed = close_orphaned_tool_calls(journal)

    assert journal.tool_calls[0].parent_tool_call_id is None
    assert isinstance(closed[0], StepCommittedEntry)
    assert closed[0].messages[0].parts == (
        ToolReturnPart(
            tool_name='run_code',
            content='\n'.join(
                (
                    format_unknown_effect_text('run_code'),
                    'Tool calls made before the process stopped:',
                    '- look_rc1__1: finished',
                    '- look_rc1__2: failed',
                    '- look_rc1__3: did not finish',
                    '- look_rc1__4: did not finish',
                )
            ),
            tool_call_id='rc1',
            outcome='interrupted',
        ),
    )
