from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core import AgentDefinition
from ovid_core.routing.models import ModelRef
from ovid_core.runtime.events import CapabilityEvent, ToolResultEvent
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.todo import InMemoryTodoStore, TodoArgs, TodoCapability, TodoService
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import ScriptedModel


def _build_model(operations: tuple[dict[str, JsonValue], ...], instructions: list[str | None]) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        instructions.append(request.instructions)
        calls = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if calls < len(operations):
            return ModelResponse(parts=(ToolCallPart('todo', operations[calls], f'todo-{calls}'),))

        return ModelResponse(parts=(TextPart('done'),))

    return FunctionModel(respond, model_name='todo')


def _build_definition(capability: TodoCapability[None]) -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(capability,),
    )


async def _collect_instructions(
    capability: TodoCapability[None],
    operations: tuple[dict[str, JsonValue], ...],
    conversation_id: ConversationId,
) -> list[str | None]:
    instructions: list[str | None] = []
    agent = await create_agent_factory({'primary': _build_model(operations, instructions)}).build(
        _build_definition(capability)
    )

    await agent.run('Track this work.', deps=None, conversation_id=conversation_id)

    return instructions


async def test_stream_emits_one_state_event_per_successful_mutation() -> None:
    capability = TodoCapability[None](service=TodoService(store=InMemoryTodoStore()))
    model = ScriptedModel(
        ('todo', {'op': 'init', 'phase': 'Plan', 'items': ['First']}, 'todo-init'),
        ('todo', {'op': 'view'}, 'todo-view'),
        ('todo', {'op': 'start', 'task': 'Absent task'}, 'todo-failed'),
    )
    agent = await create_agent_factory({'primary': model.build_model()}).build(_build_definition(capability))

    async with agent.stream('Track this work.', deps=None) as stream:
        events = [event async for event in stream]

    (emitted,) = [event for event in events if isinstance(event, CapabilityEvent)]
    results = {event.tool_call_id: event for event in events if isinstance(event, ToolResultEvent)}
    assert (emitted.capability_id, emitted.event, emitted.tool_call_id, emitted.tool_name) == (
        'todo',
        'todo.state',
        'todo-init',
        'todo',
    )
    assert emitted.payload == results['todo-init'].content
    assert results['todo-failed'].outcome == 'failed'


async def test_reminder_renders_active_task_on_later_requests() -> None:
    service = TodoService(store=InMemoryTodoStore())
    conversation_id = ConversationId.new()
    operations: tuple[dict[str, JsonValue], ...] = (
        {'op': 'init', 'phase': 'Build', 'items': ['First', 'Second', 'Third']},
        {'op': 'block', 'task': 'Second', 'reason': 'waiting'},
    )

    instructions = await _collect_instructions(
        TodoCapability[None](service=service, reminder=True), operations, conversation_id
    )

    assert instructions[0] is not None
    assert 'Plan:' not in instructions[0]
    assert instructions[1] is not None
    assert instructions[1].endswith('Plan: Build › First (3 actionable, 0 blocked)')
    assert instructions[2] is not None
    assert instructions[2].endswith('Plan: Build › First (2 actionable, 1 blocked)')


async def test_reminder_reports_missing_active_task() -> None:
    service = TodoService(store=InMemoryTodoStore())
    conversation_id = ConversationId.new()
    await service.apply(conversation_id, TodoArgs(op='init', phase='Build', items=('Only',)))
    await service.apply(conversation_id, TodoArgs(op='block', task='Only'))

    instructions = await _collect_instructions(
        TodoCapability[None](service=service, reminder=True), (), conversation_id
    )

    assert instructions[0] is not None
    assert instructions[0].endswith('Plan: no active task (0 actionable, 1 blocked)')


async def test_default_capability_keeps_instructions_unchanged() -> None:
    service = TodoService(store=InMemoryTodoStore())
    conversation_id = ConversationId.new()
    operations: tuple[dict[str, JsonValue], ...] = ({'op': 'init', 'phase': 'Build', 'items': ['First']},)
    capability = TodoCapability[None](service=service)

    instructions = await _collect_instructions(capability, operations, conversation_id)

    assert len(set(instructions)) == 1
    assert capability.build_descriptor(source='caller').dynamic_instructions == 0
    assert (
        TodoCapability[None](service=service, reminder=True).build_descriptor(source='caller').dynamic_instructions == 1
    )
