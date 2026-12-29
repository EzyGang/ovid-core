"""Replay one scripted 200-step coding session with no pruning, the harness pair and the pruning capability."""

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic_ai.capabilities import CompactionThreshold
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import ClearToolResults, DeduplicateFileReads, estimate_token_count
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentRunPolicy, BaseModel
from ovid_core.adapters.pydantic_ai import wrap_pydantic_ai_capability
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.compaction import ContextPruningCapability, InMemoryPrunedResultStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.read import ReadCapability, Resource, ResourceLimits, ResourceRequest, ResourceSpec
from ovid_core.routing import ModelRef
from ovid_core.tools import BaseTool, ToolExecutionContext, ToolResult
from tests.support.agent_helpers import create_agent_factory


STEPS = 200
WINDOW = 200_000
COLD_AFTER = 5_400
START = datetime(2026, 12, 9, 9, tzinfo=UTC)


class PathArguments(BaseModel):
    path: str


class ScriptTool(BaseTool[None, PathArguments, ToolResult]):
    description = 'Run one scripted step.'
    args_type = PathArguments
    result_type = ToolResult

    def __init__(self, tool_id: str, lines: int) -> None:
        self.id = tool_id
        self._lines = lines

    async def execute(self, context: ToolExecutionContext[None], arguments: PathArguments) -> ToolResult:
        del context
        return ToolResult(content=''.join(f'{self.id} {arguments.path}: output line {n}\n' for n in range(self._lines)))


@dataclass(frozen=True, slots=True)
class SourceScheme:
    """Read `src://file<N>.py` as a source file of a size that depends on N."""

    id: str = 'src'
    scheme: str = 'src'
    spec: ResourceSpec = ResourceSpec(backing='virtual', selectors='lines')

    def get_prompt_doc(self) -> None:
        return None

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        del request, limits, context
        size = 150 + 40 * int(url.removeprefix('src://file').removesuffix('.py'))
        return Resource(text=''.join(f'def function_{n}(value): return value + {n}\n' for n in range(size)))


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionCapability(BaseCapability[None]):
    id: str = 'session'
    contributions: CapabilityContributions[None] = field(
        default=CapabilityContributions(
            tools=(ScriptTool('edit', 1), ScriptTool('bash', 300)), resource_schemes=(SourceScheme(),)
        )
    )


def _build_call(step: int) -> ToolCallPart:
    """Read a file, edit it, read it again, then run the tests with a long output."""
    path = f'file{(step // 4 * 3) % 10}.py'
    tool, target = [('read', f'src://{path}'), ('edit', path), ('read', f'src://{path}'), ('bash', 'pytest')][step % 4]
    return ToolCallPart(tool, {'path': target}, f'call-{step}')


@dataclass
class Replay:
    sent: int = 0
    rewritten: int = 0
    cost: float = 0
    previous: list[ModelMessage] = field(default_factory=list)
    sizes: dict[int, tuple[ModelMessage, int]] = field(default_factory=dict)

    def record(self, messages: list[ModelMessage], cold: bool) -> int:
        sizes = [self._measure_size(message) for message in messages]
        same = 0
        while same < min(len(messages), len(self.previous)) and messages[same] == self.previous[same]:
            same += 1
        sent = sum(sizes)
        rewritten = sent if cold else sum(sizes[same:])
        self.sent += sent
        self.rewritten += rewritten
        self.cost += 1.25 * rewritten + 0.1 * (sent - rewritten)
        self.previous = list(messages)
        return sent

    def _measure_size(self, message: ModelMessage) -> int:
        cached = self.sizes.get(id(message))
        if cached is None or cached[0] is not message:
            cached = (message, estimate_token_count([message]))
            self.sizes[id(message)] = cached
        return cached[1]


async def _replay(mocker: MockerFixture, *capabilities: BaseCapability[None]) -> Replay:
    replay = Replay()
    clock = [START]
    mocker.patch('ovid_core.adapters.pydantic_ai.pruning.datetime').now.side_effect = lambda tz: clock[0]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del info
        step = sum(isinstance(message, ModelResponse) for message in messages)
        gap = timedelta(hours=2) if step == STEPS // 2 else timedelta(seconds=20)
        clock[0] += gap
        sent = replay.record(messages, cold=gap.total_seconds() > COLD_AFTER)
        parts = [_build_call(step)] if step < STEPS else [TextPart('done')]
        return ModelResponse(parts=parts, usage=RequestUsage(input_tokens=sent, output_tokens=20), timestamp=clock[0])

    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(*capabilities, SessionCapability(), ReadCapability[None]()),
        policy=AgentRunPolicy(limits=AgentUsageLimits(requests=STEPS + 1)),
    )
    model = FunctionModel(respond, model_name='replay', profile=ModelProfile(context_window=WINDOW))
    agent = await create_agent_factory({'primary': model}).build(definition)
    await agent.run('Fix the failing tests.', deps=None)

    return replay


async def test_pruning_sends_fewer_tokens_than_no_pruning_and_rewrites_less_than_the_harness_pair(
    mocker: MockerFixture,
) -> None:
    def get_file_key(call: ToolCallPart) -> str | None:
        return str(call.args_as_dict()['path']) if call.tool_name == 'read' else None

    harness = (
        wrap_pydantic_ai_capability(DeduplicateFileReads[None](file_key=get_file_key)),
        wrap_pydantic_ai_capability(ClearToolResults[None]()),
        wrap_pydantic_ai_capability(CompactionThreshold(tokens=WINDOW // 2)),
    )
    pruning = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore())

    results = {
        'no pruning': await _replay(mocker),
        'harness pair': await _replay(mocker, *harness),
        'context pruning': await _replay(mocker, pruning),
    }

    for name, replay in results.items():
        print(f'{name}: sent {replay.sent}, rewritten {replay.rewritten}, cache cost {replay.cost:.0f}')
    assert results['context pruning'].sent < results['no pruning'].sent
    assert results['context pruning'].rewritten < results['harness pair'].rewritten
