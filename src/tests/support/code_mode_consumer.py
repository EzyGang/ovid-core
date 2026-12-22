import os
import subprocess
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolCallPart
from pydantic_ai.messages import ToolReturnPart as PydanticToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ovid_core import BaseModel
from ovid_core.agents import AgentDefinition
from ovid_core.capabilities import BaseCapability, CapabilityContributions, CodeModeCapabilityConfig, ProviderCapability
from ovid_core.hooks import BaseToolHook
from ovid_core.routing import ModelRef
from ovid_core.runtime import AgentEvent, RunResult
from ovid_core.tools import BaseTool, ToolEffect, ToolExecutionContext, ToolResult
from tests.support.agent_helpers import create_agent_factory


def list_monty_children() -> list[str]:
    listing = subprocess.run(['ps', '-A', '-o', 'ppid=,command='], capture_output=True, text=True, check=True).stdout
    parent = str(os.getpid())

    return [line for line in listing.splitlines() if line.split()[0] == parent and 'monty' in line.lower()]


class LookupArguments(BaseModel):
    key: str
    options: dict[str, list[int]] = {}


class LookupTool(BaseTool[None, LookupArguments, ToolResult]):
    id = 'lookup'
    description = 'Look up one key.'
    args_type = LookupArguments
    result_type = ToolResult
    effect = ToolEffect(kind='read', replay='safe')

    def __init__(self) -> None:
        self.script_calls: list[tuple[str, bool]] = []

    async def execute(self, context: ToolExecutionContext[None], arguments: LookupArguments) -> ToolResult:
        self.script_calls.append((context.tool_call_id, context.script_call))
        if arguments.key == 'boom':
            raise ValueError('lookup broke')
        if arguments.key == 'workers':
            return ToolResult(content=len(list_monty_children()))

        return ToolResult(content=f'value of {arguments.key}')


class PromptTool(LookupTool):
    id = 'prompt_user'
    description = 'Ask the user.'
    scriptable = False


class WriteTool(LookupTool):
    id = 'write_note'
    description = 'Write a note.'
    effect = ToolEffect(kind='workspace_write', replay='unsafe')

    async def execute(self, context: ToolExecutionContext[None], arguments: LookupArguments) -> ToolResult:
        result = await super().execute(context, arguments)
        return result.model_copy(update={'metadata': {'changed_paths': [arguments.key]}})


class LookupMatch(BaseModel):
    line: int
    text: str


class LookupResult(BaseModel):
    key: str
    matches: list[LookupMatch]


class ShapedLookupTool(LookupTool):
    id = 'shaped_lookup'
    description = 'Look up one key and give a script its matches.'
    script_result_type = LookupResult

    async def execute(self, context: ToolExecutionContext[None], arguments: LookupArguments) -> ToolResult:
        if not context.script_call:
            return await super().execute(context, arguments)

        result = LookupResult(key=arguments.key, matches=[LookupMatch(line=1, text=f'value of {arguments.key}')])
        return ToolResult(content=result.model_dump(mode='json'))


@dataclass(frozen=True, slots=True)
class CodeRun:
    infos: tuple[AgentInfo, ...]
    requests: tuple[tuple[ModelMessage, ...], ...]
    result: RunResult[str]
    events: tuple[AgentEvent, ...]

    def get_returns(self, step: int) -> dict[str, PydanticToolReturnPart]:
        request = self.requests[step][-1]
        assert isinstance(request, ModelRequest)

        return {part.tool_call_id: part for part in request.parts if isinstance(part, PydanticToolReturnPart)}


def call_code(code: str, tool_call_id: str = 'rc1') -> ToolCallPart:
    return ToolCallPart('run_code', {'code': code}, tool_call_id=tool_call_id)


async def run_code_mode(
    steps: Sequence[Sequence[ToolCallPart]],
    *,
    capabilities: tuple[BaseCapability[None], ...] = (),
    tools: tuple[BaseTool[None, LookupArguments, ToolResult], ...] = (),
    hooks: tuple[BaseToolHook[None], ...] = (),
    config: CodeModeCapabilityConfig = CodeModeCapabilityConfig(),
) -> CodeRun:
    infos: list[AgentInfo] = []
    requests: list[tuple[ModelMessage, ...]] = []

    async def scripted(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        infos.append(info)
        requests.append(tuple(messages))
        step = len(requests) - 1
        if step >= len(steps):
            yield 'Done.'
            return

        yield {
            index: DeltaToolCall(name=part.tool_name, json_args=part.args_as_json_str(), tool_call_id=part.tool_call_id)
            for index, part in enumerate(steps[step])
        }

    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(
            ProviderCapability(id='code_mode', config=config),
            BaseCapability[None](id='tools', contributions=CapabilityContributions(tools=tools)),
            *capabilities,
        ),
        hooks=hooks,
    )
    agent = await create_agent_factory({'primary': FunctionModel(stream_function=scripted)}).build(definition)

    async with agent.stream('Go.', deps=None) as stream:
        events = tuple([event async for event in stream])
    result = stream.result
    assert isinstance(result, RunResult)

    return CodeRun(infos=tuple(infos), requests=tuple(requests), result=result, events=events)
