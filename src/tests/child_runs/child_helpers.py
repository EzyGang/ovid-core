import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from uuid import uuid5

from pydantic import JsonValue, TypeAdapter
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ovid_core import AgentDefinition, AgentRunPolicy, AgentUsageLimits, OvidAgent
from ovid_core.capabilities import BaseCapability
from ovid_core.child_runs import ChildProfile, ChildRunCapability, ChildRunMetadata
from ovid_core.persistence import InMemoryConversationStore
from ovid_core.routing import ModelRef
from ovid_core.runs import RunCoordinator
from ovid_core.runtime import AgentEvent, ConversationId, DeferredRunResult, RunResult
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.tools import DeferredToolResume, InterruptedRunResume
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import agent_factory
from tests.support.deferred_consumer import RecordingTool, ScriptedModel


type Call = tuple[str, dict[str, JsonValue], str]

EVENTS: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


def task(prompt: str = 'Read the file.', *, call_id: str = 'p1', resume: str | None = None) -> Call:
    arguments: dict[str, JsonValue] = {'profile': 'explore', 'prompt': prompt}
    if resume is not None:
        arguments['resume'] = resume

    return 'task', arguments, call_id


def child_conversation(parent: ConversationId, call_id: str = 'p1') -> ConversationId:
    return ConversationId(root=uuid5(parent.root, call_id))


def last_return(parent: ScriptedModel) -> ToolReturnPart:
    part = parent.requests[-1][-1].parts[0]
    assert isinstance(part, ToolReturnPart)

    return part


def last_metadata(parent: ScriptedModel) -> ChildRunMetadata:
    return ChildRunMetadata.model_validate(last_return(parent).metadata)


class ChildModel:
    """Call the given tools on the first request, then answer `child answer` in two text deltas.

    A stalling child sends the first delta, sets `stalled` and waits until it is cancelled.
    """

    def __init__(self, *calls: Call, stall: bool = False, pause: float = 0) -> None:
        self.calls = calls
        self.stall = stall
        self.pause = pause
        self.stalled = asyncio.Event()
        self.tools: list[list[str]] = []
        self.running = 0
        self.max_running = 0

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        self.tools.append(sorted(tool.name for tool in info.function_tools))
        if self.calls and not any(isinstance(message, ModelResponse) for message in messages):
            yield {
                index: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=call_id)
                for index, (name, args, call_id) in enumerate(self.calls)
            }
            return

        self.running += 1
        self.max_running = max(self.max_running, self.running)
        yield 'child '
        await asyncio.sleep(self.pause)
        if self.stall:
            self.stalled.set()
            await asyncio.Event().wait()
        self.running -= 1
        yield 'answer'

    def model(self) -> FunctionModel:
        return FunctionModel(stream_function=self.stream, model_name='child')


@dataclass(slots=True)
class ParentRun:
    events: list[AgentEvent] = field(default_factory=list)
    result: RunResult[str] | DeferredRunResult | None = None

    @property
    def child_events(self) -> list[CapabilityEvent]:
        return [event for event in self.events if isinstance(event, CapabilityEvent)]


async def child_agent(
    parent: ScriptedModel,
    child: ChildModel,
    store: InMemoryConversationStore,
    *,
    child_tools: Sequence[RecordingTool] = (),
    child_capabilities: tuple[BaseCapability[AgentDependencies], ...] = (),
    limits: AgentUsageLimits = AgentUsageLimits(),
    timeout_seconds: float = 1_800,
    max_running: int = 4,
    policy: AgentRunPolicy = AgentRunPolicy(),
) -> OvidAgent[AgentDependencies, str]:
    factory = agent_factory({'parent': parent.model(), 'child': child.model()})
    child_definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='child'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset(child_tools),),
        capabilities=child_capabilities,
    )
    profile = ChildProfile(
        name='explore',
        description='Read files.',
        agent=await factory.build(child_definition),
        limits=limits,
        timeout_seconds=timeout_seconds,
    )
    capability = ChildRunCapability[AgentDependencies](
        profiles=(profile,), store_for=lambda _: store, max_running=max_running
    )

    return await factory.build(
        AgentDefinition[AgentDependencies, str](
            model=ModelRef(name='parent'),
            deps_type=AgentDependencies,
            output_type=str,
            capabilities=(capability,),
            policy=policy,
        )
    )


async def run_parent(
    agent: OvidAgent[AgentDependencies, str],
    store: InMemoryConversationStore,
    conversation_id: ConversationId,
    *,
    prompt: str | None = 'Go.',
    resume: DeferredToolResume | InterruptedRunResume | None = None,
    run: ParentRun | None = None,
) -> ParentRun:
    run = run or ParentRun()
    coordinator = RunCoordinator(store, shutdown_grace_seconds=1, resume_restart_limit=3)
    async with coordinator.stream(
        agent,
        prompt,
        resume=resume,
        deps=AgentDependencies(prefix='p'),
        conversation_id=conversation_id,
        run_id=None,
        usage_tracker=None,
        client_request_id=None,
        pending=None,
    ) as stream:
        async for event in stream:
            run.events.append(event)
        run.result = stream.result

    return run
