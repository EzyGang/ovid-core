import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any, Self

from ovid_core import AgentDefinition, AgentRunPolicy, BaseModel, ObservabilityConfig
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.hooks import BaseToolHook, ToolCall
from ovid_core.routing import ModelRef, ModelRouteRef
from ovid_core.runtime import RunContext
from ovid_core.tools import BaseTool, BaseToolset, ToolExecutionContext, ToolResult


@dataclass(slots=True)
class AgentDependencies:
    prefix: str
    events: list[str] = field(default_factory=list)
    started: asyncio.Event = field(default_factory=asyncio.Event)


class StructuredAnswer(BaseModel):
    value: str


class AddArguments(BaseModel):
    left: int
    right: int


class AddTool(BaseTool[AgentDependencies, AddArguments, ToolResult]):
    id = 'add'
    description = 'Add two integers.'
    args_type = AddArguments
    result_type = ToolResult

    async def execute(
        self,
        context: ToolExecutionContext[AgentDependencies],
        arguments: AddArguments,
    ) -> ToolResult:
        context.run.deps.events.append(f'{context.run.deps.prefix}:add')

        return ToolResult(content=arguments.left + arguments.right)


class WaitArguments(BaseModel):
    value: str


class WaitTool(BaseTool[AgentDependencies, WaitArguments, ToolResult]):
    id = 'wait'
    description = 'Wait until cancelled.'
    args_type = WaitArguments
    result_type = ToolResult

    def __init__(self) -> None:
        self.cancelled = False

    async def execute(
        self,
        context: ToolExecutionContext[AgentDependencies],
        arguments: WaitArguments,
    ) -> ToolResult:
        del arguments
        context.run.deps.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise

        raise AssertionError('unreachable')


class ConsumerToolset(BaseToolset[AgentDependencies]):
    id = 'consumer'

    def __init__(self, tools: Sequence[BaseTool[AgentDependencies, Any, Any]]) -> None:
        self._tools = tools

    async def get_tools(
        self,
        context: RunContext[AgentDependencies],
    ) -> Sequence[BaseTool[AgentDependencies, Any, Any]]:
        del context
        return self._tools


class TrackingToolset(BaseToolset[AgentDependencies]):
    """Count the lifecycle calls. A test can change `tools` between two listings."""

    id = 'arithmetic'

    def __init__(
        self, tools: Sequence[BaseTool[AgentDependencies, Any, Any]], *, replace_on_step: bool = False
    ) -> None:
        self.tools = tools
        self.replace_on_step = replace_on_step
        self.entered = 0
        self.exited = 0
        self.steps = 0

    async def prepare_for_step(self, context: RunContext[AgentDependencies]) -> Self:
        del context
        self.steps += 1
        return type(self)(self.tools) if self.replace_on_step else self

    async def __aenter__(self) -> Self:
        self.entered += 1
        return self

    async def __aexit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        del exception_type, exception, traceback
        self.exited += 1
        return None

    async def get_tools(
        self,
        context: RunContext[AgentDependencies],
    ) -> Sequence[BaseTool[AgentDependencies, Any, Any]]:
        del context
        return self.tools


class RecordingHook(BaseToolHook[AgentDependencies]):
    async def handle_before_tool(self, context: ToolExecutionContext[AgentDependencies], call: ToolCall) -> None:
        context.run.deps.events.append(f'before:{call.tool_id}')

    async def handle_after_tool(
        self,
        context: ToolExecutionContext[AgentDependencies],
        call: ToolCall,
        result: ToolResult,
    ) -> None:
        del result
        context.run.deps.events.append(f'after:{call.tool_id}')


def build_structured_definition(
    *,
    model: ModelRef | ModelRouteRef,
    tool: AddTool,
    hook: RecordingHook,
    policy: AgentRunPolicy = AgentRunPolicy(),
    observability: ObservabilityConfig = ObservabilityConfig(),
) -> AgentDefinition[AgentDependencies, StructuredAnswer]:
    capability = BaseCapability[AgentDependencies](
        id='arithmetic',
        contributions=CapabilityContributions(
            instructions=('Use the add tool before answering.',),
            tools=(tool,),
        ),
    )

    return AgentDefinition(
        model=model,
        deps_type=AgentDependencies,
        output_type=StructuredAnswer,
        instructions=('Return a structured answer.',),
        capabilities=(capability,),
        hooks=(hook,),
        policy=policy,
        observability=observability,
    )


def build_waiting_definition(
    *,
    tool: WaitTool,
    policy: AgentRunPolicy = AgentRunPolicy(),
) -> AgentDefinition[AgentDependencies, str]:
    return AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset((tool,)),),
        policy=policy,
    )


def build_text_definition() -> AgentDefinition[AgentDependencies, str]:
    capability = BaseCapability[AgentDependencies](
        id='writing',
        contributions=CapabilityContributions(instructions=('Write plain text.',)),
    )

    return AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(capability,),
    )
