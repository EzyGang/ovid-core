import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence

from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ovid_core import AgentDefinition, AgentRunPolicy
from ovid_core.messages import AgentMessage, MessagePart, TextPart, ToolCallPart, UserPromptPart
from ovid_core.messages import ToolReturnPart as OvidToolReturnPart
from ovid_core.persistence import ConversationStore
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId
from ovid_core.server import (
    AgentRegistration,
    CommandRegistration,
    LifecycleCallback,
    ServerConfig,
    allow_parent_process,
    create_stdio_server,
)
from ovid_core.tools import ToolExecutionContext, ToolResult
from tests.server.server_helpers import build_dependencies
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import RecordingTool, ValueArguments
from tests.support.stdio_frames import StdioStep, feed_server


type StreamFunction = Callable[[list[ModelMessage], AgentInfo], AsyncIterator[str | DeltaToolCalls]]


class WaitingTool(RecordingTool):
    id = 'wait'

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()

    async def execute(self, context: ToolExecutionContext[AgentDependencies], arguments: ValueArguments) -> ToolResult:
        del context, arguments
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError('unreachable')


class AppendOnlyStore:
    def __init__(self) -> None:
        self.messages: tuple[AgentMessage, ...] = ()

    async def load(self, conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
        del conversation_id
        return self.messages

    async def append(self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None:
        del conversation_id
        self.messages += messages


def build_tool_call(name: str, call_id: str) -> DeltaToolCalls:
    return {0: DeltaToolCall(name=name, json_args=json.dumps({'value': 1}), tool_call_id=call_id)}


def count_returned_calls(messages: Sequence[ModelMessage]) -> int:
    return sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)


def find_unanswered_calls(messages: Sequence[ModelMessage]) -> set[str]:
    calls = {
        call.tool_call_id for message in messages if isinstance(message, ModelResponse) for call in message.tool_calls
    }
    answered = {
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }

    return calls - answered


async def build_registration(
    stream: StreamFunction,
    tools: Sequence[RecordingTool] = (),
    *,
    policy: AgentRunPolicy = AgentRunPolicy(),
) -> AgentRegistration[AgentDependencies, str]:
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset(tools),),
        policy=policy,
    )
    agent = await create_agent_factory({'primary': FunctionModel(stream_function=stream, model_name='partial')}).build(
        definition
    )

    return AgentRegistration(id='writer', description='Write with tools.', agent=agent, dependencies=build_dependencies)


def get_shape(messages: Sequence[AgentMessage]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Summarize stored messages as role, state and part labels."""
    return [(message.role, message.state, tuple(_get_label(part) for part in message.parts)) for message in messages]


def build_boundary(text: str) -> tuple[str, str, tuple[str, ...]]:
    return ('response', 'interrupted', (f'text:[Run ended: {text}]',))


def get_failure(frames: list[dict[str, JsonValue]], request_id: str) -> tuple[list[JsonValue], JsonValue]:
    """Return the `persisted` values of the run_failed events and the error code of the request."""
    own = [frame for frame in frames if frame['request_id'] == request_id]
    persisted = [
        event.get('persisted')
        for frame in own
        if isinstance(event := frame.get('event'), dict) and event['kind'] == 'run_failed'
    ]
    error = own[-1]['error']
    assert isinstance(error, dict)

    return persisted, error['code']


def _get_label(part: MessagePart) -> str:
    if isinstance(part, ToolCallPart):
        return f'call:{part.tool_call_id}'
    if isinstance(part, OvidToolReturnPart):
        return f'return:{part.tool_call_id}:{part.outcome}'
    if isinstance(part, TextPart | UserPromptPart):
        return f'{part.kind}:{part.content}'

    return type(part).__name__


async def open_stdio_session(
    agent: AgentRegistration[AgentDependencies, str],
    store: ConversationStore | None,
    *steps: StdioStep,
    config: ServerConfig = ServerConfig(),
    commands: Sequence[CommandRegistration] = (),
    shutdown: LifecycleCallback | None = None,
    disconnected: Callable[[], None] | None = None,
) -> list[dict[str, JsonValue]]:
    """Feed the steps to a server with this agent. See `feed_server`."""
    server = create_stdio_server(
        agents=(agent,),
        authorize=allow_parent_process,
        store=store,
        config=config,
        commands=commands,
        shutdown=shutdown,
        disconnected=disconnected,
    )

    return await feed_server(server, *steps)
