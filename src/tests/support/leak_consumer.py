import json
from collections.abc import AsyncIterator, Callable

from pydantic import JsonValue, TypeAdapter
from pydantic_ai.capabilities import Capability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaThinkingCalls, DeltaToolCall, FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from ovid_core import AgentDefinition, AgentRunPolicy, BaseModel, ObservabilityConfig
from ovid_core.adapters.pydantic_ai import wrap_pydantic_ai_capability
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.errors import ToolExecutionError, ToolRetryError
from ovid_core.hooks import BaseToolHook, ToolCall
from ovid_core.messages import TextContent
from ovid_core.redaction import SecretRedactor
from ovid_core.routing import ModelRef
from ovid_core.runtime import AgentEvent, RunResult, TextDeltaEvent
from ovid_core.runtime.events import ThinkingDeltaEvent
from ovid_core.tools import BaseTool, ToolExecutionContext, ToolResult
from tests.support.agent_helpers import create_agent_factory


SECRET = 'sk-live-0123456789'
LABEL = '[secret: key]'

type Delta = str | dict[int, DeltaToolCall] | DeltaThinkingCalls


class LeakArguments(BaseModel):
    how: str
    text: str = ''


class LeakTool(BaseTool[None, LeakArguments, ToolResult]):
    id = 'leak'
    description = 'Give the key in the requested way.'
    args_type = LeakArguments
    result_type = ToolResult

    async def execute(self, context: ToolExecutionContext[None], arguments: LeakArguments) -> ToolResult:
        failures = {
            'execution': ToolExecutionError(f'No access with {SECRET}'),
            'retry': ToolRetryError(f'Do not use {SECRET}'),
            'crash': OSError(5, f'Bad header {SECRET}'),
            'cut': ToolExecutionError(f'{"x" * 1_970}{SECRET}'),
        }
        if arguments.how in failures:
            raise failures[arguments.how]
        if arguments.how == 'events':
            await context.report_progress(f'Use {SECRET}', data={SECRET: [SECRET]})
            await context.emit('leak.used', {SECRET: SECRET})
            context.enqueue(f'Remember {SECRET}')
            context.enqueue((TextContent(content=f'Also {SECRET}'),))
        if arguments.how == 'long':
            return ToolResult(content=f'{"x" * 90}{SECRET}{"y" * 400}')

        return ToolResult(content={SECRET: 'key'}, metadata={SECRET: SECRET})


class LeakyHook(BaseToolHook[None]):
    """Record what the hook sees, and write the key into the result."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def handle_after_tool(
        self, context: ToolExecutionContext[None], call: ToolCall, result: ToolResult
    ) -> ToolResult:
        self.seen.append(f'{call} {result} {context.redactor.redact(SECRET)}')
        return ToolResult(content=f'Hook {SECRET}')

    async def handle_tool_error(
        self, context: ToolExecutionContext[None], call: ToolCall, error: ToolExecutionError
    ) -> ToolResult:
        del context, call
        self.seen.append(str(error))
        return ToolResult(content=f'Recovered {SECRET}')


def build_upstream_tool(function: Callable[..., str]) -> BaseCapability[None]:
    toolset = FunctionToolset[None]([function])

    return wrap_pydantic_ai_capability(Capability[None](id=function.__name__, toolsets=[toolset]))


class LeakRun:
    """Run an agent with a redactor, and collect each exit of the run.

    The model first calls `tool` when it is set. Then it answers with the deltas, and `failure` ends that answer.
    """

    def __init__(self, *deltas: Delta, tool: str | None = 'leak', failure: Exception | None = None) -> None:
        self.deltas = deltas or ('Done.',)
        self.tool = tool
        self.failure = failure
        self.arguments: dict[str, JsonValue] = {}
        self.requests: list[list[ModelMessage]] = []
        self.events: list[AgentEvent] = []
        self.result: RunResult[str] | None = None

    async def respond(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[Delta]:
        del info
        self.requests.append(list(messages))
        if len(self.requests) == 1 and self.tool is not None:
            yield {0: DeltaToolCall(name=self.tool, json_args=json.dumps(self.arguments), tool_call_id='call-1')}
            return
        for delta in self.deltas:
            yield delta
        if self.failure is not None:
            raise self.failure

    async def run(
        self,
        how: str = 'key',
        *,
        capabilities: tuple[BaseCapability[None], ...] = (),
        hooks: tuple[BaseToolHook[None], ...] = (),
        policy: AgentRunPolicy = AgentRunPolicy(),
        arguments: dict[str, JsonValue] | None = None,
    ) -> LeakRun:
        self.arguments = {'how': how} if arguments is None else arguments
        leak = BaseCapability[None](id='leak', contributions=CapabilityContributions(tools=(LeakTool(),)))
        definition = AgentDefinition[None, str](
            model=ModelRef(name='primary'),
            deps_type=type(None),
            output_type=str,
            capabilities=(leak, *capabilities),
            hooks=hooks,
            policy=policy,
            observability=ObservabilityConfig(stream_thinking=True),
            redactor=SecretRedactor((('key', SECRET),)),
        )
        model = FunctionModel(stream_function=self.respond)
        agent = await create_agent_factory({'primary': model}).build(definition)

        async with agent.stream('Go.', deps=None) as stream:
            async for event in stream:
                self.events.append(event)
        assert isinstance(stream.result, RunResult)
        self.result = stream.result

        return self

    @property
    def exits(self) -> str:
        """The later model requests, the events, and the messages that a store gets."""
        events = TypeAdapter(list[AgentEvent]).dump_json(self.events).decode()
        stored = () if self.result is None else self.result.messages

        return f'{self.requests[1:]}\n{events}\n{"".join(message.model_dump_json() for message in stored)}'

    def get_text(self, kind: type[TextDeltaEvent | ThinkingDeltaEvent]) -> str:
        return ''.join(event.content for event in self.events if isinstance(event, kind))
