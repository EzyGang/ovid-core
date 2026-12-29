from collections.abc import AsyncIterator
from dataclasses import dataclass

from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.capabilities import AbstractCapability, Hooks, ValidatedToolArgs
from pydantic_ai.messages import CapabilityEvent as PydanticCapabilityEvent
from pydantic_ai.messages import (
    CustomEvent,
    ModelMessage,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    UnknownCapabilityEvent,
)
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.models.function import (
    AgentInfo,
    BuiltinToolCallsReturns,
    DeltaThinkingCalls,
    DeltaThinkingPart,
    DeltaToolCall,
    DeltaToolCalls,
    FunctionModel,
)
from pydantic_ai.tools import ToolDefinition

from ovid_core import AgentDefinition, ObservabilityConfig
from ovid_core.adapters.pydantic_ai import wrap_pydantic_ai_capability
from ovid_core.adapters.pydantic_ai._events import OvidCapabilityToolProgress
from ovid_core.capabilities import BaseCapability
from ovid_core.routing import ModelRef
from ovid_core.runtime.events import (
    AgentEvent,
    CapabilityEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import ScriptedModel
from tests.support.progress_consumer import BuildTool, BuildToolset


@dataclass(kw_only=True)
class _ToolChecked(PydanticCapabilityEvent, namespace='audit', name='tool_checked'):
    verdict: str
    digest: bytes


@dataclass(kw_only=True)
class _AppNote(CustomEvent):
    text: str


@dataclass
class _AuditCapability(AbstractCapability[None]):
    async def before_model_request(
        self,
        ctx: PydanticRunContext[None],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        await ctx.emit(OvidCapabilityToolProgress(message='outside a tool'))
        return request_context

    async def after_tool_execute[Result](
        self,
        ctx: PydanticRunContext[None],
        *,
        call: PydanticToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Result,
    ) -> Result:
        del tool_def, args
        await ctx.emit(_ToolChecked(verdict='clean', digest=b'ok'))
        await ctx.emit(UnknownCapabilityEvent(kind='remote.status', data={'call': call.tool_call_id}))
        return result


def _build_definition(
    *capabilities: BaseCapability[None],
    observability: ObservabilityConfig = ObservabilityConfig(),
) -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        toolsets=(BuildToolset(BuildTool()),),
        capabilities=capabilities,
        observability=observability,
    )


async def _collect_events(model: FunctionModel, definition: AgentDefinition[None, str]) -> list[AgentEvent]:
    agent = await create_agent_factory({'primary': model}).build(definition)
    async with agent.stream('Go.', deps=None) as stream:
        return [event async for event in stream]


async def _stream_thinking(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaThinkingCalls]:
    del messages, info
    yield {0: DeltaThinkingPart(content='Plan ')}
    yield {0: DeltaThinkingPart(content='steps.')}
    yield {0: DeltaThinkingPart(signature='sig')}
    yield 'Answer.'


async def test_thinking_stream_yields_thinking_deltas_before_text() -> None:
    events = await _collect_events(FunctionModel(stream_function=_stream_thinking), _build_definition())

    content = [
        (event.kind, event.content) for event in events if isinstance(event, ThinkingDeltaEvent | TextDeltaEvent)
    ]
    assert content == [('thinking_delta', 'Plan '), ('thinking_delta', 'steps.'), ('text_delta', 'Answer.')]
    assert [event.kind for event in events].count('model_request_started') == 1
    assert [event.sequence for event in events] == list(range(len(events)))


async def test_thinking_deltas_stay_out_of_the_stream_when_disabled() -> None:
    definition = _build_definition(observability=ObservabilityConfig(stream_thinking=False))

    events = await _collect_events(FunctionModel(stream_function=_stream_thinking), definition)

    assert [event.kind for event in events if event.kind in ('thinking_delta', 'text_delta')] == ['text_delta']


async def test_pydantic_ai_capability_events_become_ovid_capability_events() -> None:
    audit = wrap_pydantic_ai_capability(_AuditCapability(id='audit'))

    events = await _collect_events(
        ScriptedModel(('build', {'target': 'app'}, 'call-1')).build_model(), _build_definition(audit)
    )

    emitted = [
        (event.capability_id, event.event, event.payload, event.tool_call_id, event.tool_name)
        for event in events
        if isinstance(event, CapabilityEvent) and event.capability_id == 'audit'
    ]
    assert emitted == [
        ('audit', 'audit.tool_checked', {'verdict': 'clean', 'digest': 'b2s='}, 'call-1', 'build'),
        ('audit', 'remote.status', {'call': 'call-1'}, 'call-1', 'build'),
    ]
    assert [event.message for event in events if event.kind == 'tool_progress'] == ['50%', 'linked']
    assert [event.sequence for event in events] == list(range(len(events)))


async def test_native_tool_parts_stream_once_as_native_tool_events() -> None:
    call = NativeToolCallPart('web_search', {'query': 'ovid'}, 'native-1', provider_name='function')
    result = NativeToolReturnPart('web_search', {'hits': 1}, 'native-1', provider_name='function')
    unnamed = NativeToolCallPart('web_search', {}, '', provider_name='function')

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | BuiltinToolCallsReturns]:
        del messages, info
        yield {0: call}
        yield {0: call}
        yield {1: result}
        yield {1: result}
        yield {2: unnamed}
        yield 'Found.'

    events = await _collect_events(FunctionModel(stream_function=respond), _build_definition())

    assert [event for event in events if isinstance(event, ToolCallEvent | ToolResultEvent)] == [
        ToolCallEvent(
            run_id=events[0].run_id,
            conversation_id=events[0].conversation_id,
            sequence=2,
            tool_name='web_search',
            arguments={'query': 'ovid'},
            tool_call_id='native-1',
            native=True,
        ),
        ToolResultEvent(
            run_id=events[0].run_id,
            conversation_id=events[0].conversation_id,
            sequence=3,
            tool_name='web_search',
            content={'hits': 1},
            tool_call_id='native-1',
            native=True,
        ),
    ]
    assert [event.kind for event in events][-4:] == ['text_delta', 'usage_update', 'usage_update', 'run_completed']


async def test_tool_arguments_in_chunks_produce_one_tool_call_event() -> None:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        if any(isinstance(message, ModelResponse) for message in messages):
            yield 'Built.'
            return
        yield {0: DeltaToolCall(name='build', json_args='{"target": ', tool_call_id='call-1')}
        yield {0: DeltaToolCall(json_args='"app"}')}

    events = await _collect_events(FunctionModel(stream_function=respond), _build_definition())

    assert [(event.tool_call_id, event.arguments) for event in events if isinstance(event, ToolCallEvent)] == [
        ('call-1', '{"target": "app"}')
    ]


async def test_application_custom_events_stay_out_of_the_stream() -> None:
    emitted: list[CustomEvent] = []

    async def annotate_request(
        ctx: PydanticRunContext[None], request_context: ModelRequestContext
    ) -> ModelRequestContext:
        emitted.append(await ctx.emit(_AppNote(text='app')))
        return request_context

    async def answer(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        yield 'Answer.'

    hooks = wrap_pydantic_ai_capability(Hooks[None](before_model_request=annotate_request))

    events = await _collect_events(FunctionModel(stream_function=answer), _build_definition(hooks))

    assert [type(event) for event in emitted] == [_AppNote]
    assert [event.kind for event in events] == [
        'run_started',
        'model_request_started',
        'text_delta',
        'usage_update',
        'usage_update',
        'run_completed',
    ]
