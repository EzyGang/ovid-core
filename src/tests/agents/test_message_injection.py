import pytest
from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.messages import ToolReturnPart as PydanticToolReturnPart
from pydantic_ai.messages import UserPromptPart as PydanticUserPromptPart

from ovid_core import AgentDefinition, AgentRunInputError, BaseModel
from ovid_core.adapters.pydantic_ai import convert_message_to_pydantic
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.errors import ProviderError, RunNotActiveError
from ovid_core.messages import AgentMessage, AppEntryPart, UserPromptPart
from ovid_core.persistence import RunJournal
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, RunId
from ovid_core.runtime.context import RunContext
from ovid_core.runtime.events import AgentEvent, MessagesEnqueuedEvent, TextDeltaEvent, ToolProgressEvent
from ovid_core.tools import BaseTool, BaseToolset, ToolExecutionContext, ToolResult
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import ScriptedModel
from tests.support.hook_consumer import EnqueueHook
from tests.support.journal_consumer import TranscriptStore
from tests.support.progress_consumer import BuildTool, BuildToolset


class _NoteArguments(BaseModel):
    pass


class _NoteTool(BaseTool[None, _NoteArguments, ToolResult]):
    id = 'note'
    description = 'Add a note for the model.'
    args_type = _NoteArguments
    result_type = ToolResult

    def __init__(self) -> None:
        self.enqueue_id: str | None = None

    async def execute(self, context: ToolExecutionContext[None], arguments: _NoteArguments) -> ToolResult:
        del arguments
        self.enqueue_id = context.enqueue('check the logs')

        return ToolResult(content='noted')


class _NoteToolset(BaseToolset[None]):
    id = 'notes'

    def __init__(self, tool: _NoteTool) -> None:
        self._tool = tool

    async def get_tools(self, context: RunContext[None]) -> tuple[_NoteTool]:
        del context
        return (self._tool,)


def _build_definition(*toolsets: BaseToolset[None]) -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'), deps_type=type(None), output_type=str, toolsets=toolsets
    )


def _get_sent_parts(messages: list[ModelMessage]) -> list[tuple[str, object]]:
    """Return the request parts after the last response, which are new in this model request."""
    responses = [index for index, message in enumerate(messages) if isinstance(message, ModelResponse)]
    start = responses[-1] + 1 if responses else 0

    return [
        (type(part).__name__, part.content)
        for message in messages[start:]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, PydanticUserPromptPart | PydanticToolReturnPart)
    ]


def _get_enqueued_ids(events: list[AgentEvent]) -> list[str]:
    return [event.enqueue_id for event in events if isinstance(event, MessagesEnqueuedEvent)]


async def test_steer_during_a_tool_reaches_the_next_model_request() -> None:
    tool = BuildTool()
    tool.release.clear()
    model = ScriptedModel(('build', {'target': 'app'}, 'call-1'))
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition(BuildToolset(tool)))
    events: list[AgentEvent] = []
    enqueue_id = ''

    async with agent.stream('Go.', deps=None) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, ToolProgressEvent) and event.message == '50%':
                enqueue_id = stream.steer('use the v2 API')
                tool.release.set()

    assert [_get_sent_parts(request) for request in model.requests] == [
        [('UserPromptPart', 'Go.')],
        [('ToolReturnPart', 'built app'), ('UserPromptPart', 'use the v2 API')],
    ]
    assert _get_enqueued_ids(events) == [enqueue_id]


async def test_follow_up_during_the_final_answer_causes_one_more_turn() -> None:
    model = ScriptedModel()
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition())
    events: list[AgentEvent] = []
    enqueue_id = ''

    async with agent.stream('Go.', deps=None) as stream:
        async for event in stream:
            events.append(event)
            if isinstance(event, TextDeltaEvent) and not enqueue_id:
                enqueue_id = stream.follow_up('now run tests')

    assert [_get_sent_parts(request) for request in model.requests] == [
        [('UserPromptPart', 'Go.')],
        [('UserPromptPart', 'now run tests')],
    ]
    assert _get_enqueued_ids(events) == [enqueue_id]
    assert events[-1].kind == 'run_completed'


async def test_steering_before_the_run_starts_and_after_the_run_ends() -> None:
    model = ScriptedModel()
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition())

    async with agent.stream('Go.', deps=None) as stream:
        early = stream.steer('early note')
        with pytest.raises(AgentRunInputError):
            stream.steer(())
        events = [event async for event in stream]

    assert _get_sent_parts(model.requests[0]) == [('UserPromptPart', 'Go.'), ('UserPromptPart', 'early note')]
    assert _get_enqueued_ids(events) == [early]
    with pytest.raises(RunNotActiveError):
        stream.follow_up('too late')


async def test_tool_enqueue_goes_next_to_the_tool_return() -> None:
    tool = _NoteTool()
    model = ScriptedModel(('note', {}, 'call-1'))
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition(_NoteToolset(tool)))
    direct = ToolExecutionContext(
        run=RunContext(deps=None, run_id=RunId.new(), conversation_id=ConversationId.new()), tool_call_id='call-2'
    )

    async with agent.stream('Go.', deps=None) as stream:
        events = [event async for event in stream]

    [second] = [message for message in model.requests[1] if isinstance(message, ModelRequest)][-1:]
    assert [(type(part).__name__, part.content) for part in second.parts] == [
        ('ToolReturnPart', 'noted'),
        ('UserPromptPart', 'check the logs'),
    ]
    assert _get_enqueued_ids(events) == [tool.enqueue_id]
    assert direct.enqueue('no run') is None


async def test_tool_hooks_run_in_agent_then_capability_agent_then_owner_order_and_can_enqueue() -> None:
    agent_hook, plugin_a, plugin_b, owner = (EnqueueHook[None](text) for text in ('agent', 'a', 'b', 'owner'))
    model = ScriptedModel(('note', {}, 'call-1'))
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(
            BaseCapability[None](id='plugin', contributions=CapabilityContributions(agent_hooks=(plugin_a,))),
            BaseCapability[None](
                id='notes',
                contributions=CapabilityContributions(
                    toolsets=(_NoteToolset(_NoteTool()),), hooks=(owner,), agent_hooks=(plugin_b,)
                ),
            ),
        ),
        hooks=(agent_hook,),
    )
    agent = await create_agent_factory({'primary': model.build_model()}).build(definition)

    async with agent.stream('Go.', deps=None) as stream:
        events = [event async for event in stream]

    hook_ids = [enqueue_id for hook in (agent_hook, plugin_a, plugin_b, owner) for enqueue_id in hook.enqueue_ids]
    assert _get_sent_parts(model.requests[1]) == [
        ('ToolReturnPart', 'noted'),
        *(('UserPromptPart', text) for text in ('check the logs', 'agent', 'a', 'b', 'owner')),
    ]
    assert _get_enqueued_ids(events)[1:] == hook_ids


async def test_app_entries_stay_in_history_and_never_reach_the_model() -> None:
    model = ScriptedModel()
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition())
    entry = AppEntryPart(entry_type='bookmark', data={'line': 3})

    first = await agent.run('One.', deps=None, entries=(entry,))
    second = await agent.run('Two.', deps=None, messages=first.history)

    assert first.messages[0].parts == (entry,)
    assert second.history[: len(first.history)] == first.history
    assert [_get_sent_parts(request) for request in model.requests] == [
        [('UserPromptPart', 'One.')],
        [('UserPromptPart', 'Two.')],
    ]
    assert [len(request) for request in model.requests] == [1, 3]
    with pytest.raises(ProviderError):
        convert_message_to_pydantic(first.messages[0])
    with pytest.raises(ValidationError):
        AgentMessage(role='request', parts=(entry, UserPromptPart(content='Mixed.')))


async def test_app_entries_start_the_journal_of_a_streamed_run() -> None:
    model = ScriptedModel()
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition())
    entry = AppEntryPart(entry_type='bookmark')
    conversation_id = ConversationId.new()
    journal = RunJournal(store=TranscriptStore(), conversation_id=conversation_id)

    async with agent.stream(
        'Go.', deps=None, conversation_id=conversation_id, journal=journal, entries=(entry,)
    ) as run:
        async for _ in run:
            pass

    assert journal.messages == run.result.messages
    assert journal.messages[0].parts == (entry,)
