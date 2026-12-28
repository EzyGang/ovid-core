import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from uuid import uuid5

from pydantic import JsonValue, TypeAdapter
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel

from ovid_core import AgentDefinition, AgentRunPolicy, AgentUsageLimits, OvidAgent
from ovid_core.capabilities import BaseCapability
from ovid_core.child_runs import BackgroundChildRuns, ChildProfile, ChildRunCapability, ChildRunMetadata
from ovid_core.persistence import InMemoryConversationStore
from ovid_core.redaction import SecretRedactor
from ovid_core.reports import ReportSink
from ovid_core.routing import ModelRef
from ovid_core.runs import RunCoordinator
from ovid_core.runtime import AgentEvent, ConversationId, DeferredRunResult, RunResult
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.server import ApplicationEvent, ServerEventHub
from ovid_core.tools import DeferredToolResume, InterruptedRunResume
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory
from tests.support.deferred_consumer import RecordingTool, ScriptedModel


type Call = tuple[str, dict[str, JsonValue], str]
type Step = tuple[Call, ...] | asyncio.Event | Callable[[list[ModelMessage]], Awaitable[tuple[Call, ...]]]

EVENTS: TypeAdapter[AgentEvent] = TypeAdapter(AgentEvent)


def build_task_call(
    prompt: str = 'Read the file.', *, call_id: str = 'p1', resume: str | None = None, background: bool = False
) -> Call:
    arguments: dict[str, JsonValue] = {'profile': 'explore', 'title': 'Read one file', 'prompt': prompt}
    if resume is not None:
        arguments['resume'] = resume
    if background:
        arguments['background'] = True

    return 'task', arguments, call_id


def get_child_conversation_id(parent: ConversationId, call_id: str = 'p1') -> ConversationId:
    return ConversationId(root=uuid5(parent.root, call_id))


def get_last_return(parent: ScriptedModel) -> ToolReturnPart:
    part = parent.requests[-1][-1].parts[0]
    assert isinstance(part, ToolReturnPart)

    return part


def get_last_metadata(parent: ScriptedModel) -> ChildRunMetadata:
    return ChildRunMetadata.model_validate(get_last_return(parent).metadata)


def build_background_task_call(call_id: str = 'b1') -> Call:
    return build_task_call(call_id=call_id, background=True)


def get_tool_results(request: list[ModelMessage]) -> dict[str, ToolReturnPart]:
    return {part.tool_call_id: part for part in request[-1].parts if isinstance(part, ToolReturnPart)}


def get_new_prompts(request: list[ModelMessage]) -> list[str]:
    """Return the user texts after the last response, which are new in this model request."""
    last = max((index for index, message in enumerate(request) if isinstance(message, ModelResponse)), default=-1)
    parts = [part for message in request[last + 1 :] for part in message.parts]

    return [str(part.content) for part in parts if isinstance(part, UserPromptPart)]


async def wait_for_event(events: AsyncIterator[CapabilityEvent | ApplicationEvent], name: str) -> CapabilityEvent:
    async for event in events:
        if isinstance(event, CapabilityEvent) and event.event == name:
            return event
    raise AssertionError(name)


class ChildModel:
    def __init__(
        self, *calls: Call, stall: bool = False, pause: float = 0, answer: str = 'answer', holds: tuple[str, ...] = ()
    ) -> None:
        self.calls = calls
        self.stall = stall
        self.pause = pause
        self.answer = answer
        self.stalled = asyncio.Event()
        self.release = asyncio.Event()
        self.holds = {prompt: asyncio.Event() for prompt in holds}
        self.requests: list[list[ModelMessage]] = []
        self.tools: list[list[str]] = []
        self.running = 0
        self.max_running = 0

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        self.requests.append(messages)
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
            await self.release.wait()
        for part in messages[0].parts:
            if isinstance(part, UserPromptPart) and str(part.content) in self.holds:
                await self.holds[str(part.content)].wait()
        self.running -= 1
        yield self.answer

    def build_model(self) -> FunctionModel:
        return FunctionModel(stream_function=self.stream, model_name='child')


class StepModel:
    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[list[ModelMessage]] = []

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        self.requests.append(messages)
        step = self.steps.pop(0) if self.steps else ()
        if isinstance(step, asyncio.Event):
            await step.wait()
        calls = () if isinstance(step, asyncio.Event) else step if isinstance(step, tuple) else await step(messages)
        if not calls:
            yield 'done'
            return

        yield {
            index: DeltaToolCall(name=name, json_args=json.dumps(args), tool_call_id=call_id)
            for index, (name, args, call_id) in enumerate(calls)
        }

    def build_model(self) -> FunctionModel:
        return FunctionModel(stream_function=self.stream, model_name='parent')


@dataclass(slots=True)
class ParentRun:
    events: list[AgentEvent] = field(default_factory=list)
    result: RunResult[str] | DeferredRunResult | None = None

    @property
    def child_events(self) -> list[CapabilityEvent]:
        return [event for event in self.events if isinstance(event, CapabilityEvent)]


def create_background_runs(
    store: InMemoryConversationStore,
    *,
    events: ServerEventHub | None = None,
    report: ReportSink | None = None,
    max_background: int = 4,
    background_limits: AgentUsageLimits | None = None,
    sibling_wait_seconds: float = 1.0,
) -> BackgroundChildRuns:
    return BackgroundChildRuns(
        history_store=store,
        events=events or ServerEventHub(),
        report=report,
        max_background=max_background,
        background_limits=background_limits,
        shutdown_grace_seconds=1,
        sibling_wait_seconds=sibling_wait_seconds,
    )


async def build_child_agent(
    parent: ScriptedModel | StepModel,
    child: ChildModel | StepModel,
    store: InMemoryConversationStore,
    *,
    child_tools: Sequence[RecordingTool] = (),
    child_capabilities: tuple[BaseCapability[AgentDependencies], ...] = (),
    limits: AgentUsageLimits = AgentUsageLimits(),
    timeout_seconds: float | None = 1_800,
    max_running: int = 4,
    policy: AgentRunPolicy = AgentRunPolicy(),
    background: BackgroundChildRuns | None = None,
    redactor: SecretRedactor | None = None,
) -> OvidAgent[AgentDependencies, str]:
    factory = create_agent_factory({'parent': parent.build_model(), 'child': child.build_model()})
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
        profiles=(profile,),
        store_for=None if background is not None else lambda _: store,
        max_running=max_running,
        background=background,
    )
    return await factory.build(
        AgentDefinition[AgentDependencies, str](
            model=ModelRef(name='parent'),
            deps_type=AgentDependencies,
            output_type=str,
            capabilities=(capability,),
            policy=policy,
            redactor=redactor,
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
