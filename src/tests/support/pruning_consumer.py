import json
from collections.abc import AsyncIterator, Awaitable, Callable

from pydantic import JsonValue
from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile

from ovid_core import AgentDefinition
from ovid_core.capabilities import BaseCapability
from ovid_core.read import ReadCapability, Resource
from ovid_core.routing import ModelRef
from ovid_core.runtime.events import CapabilityEvent
from tests.support.resource_consumer import FakeScheme, HandlerCapability


TEXT = ''.join(f'line {index} of the file\n' for index in range(400))

type Observer = Callable[[list[ModelMessage]], Awaitable[None]]


async def ignore(messages: list[ModelMessage]) -> None:
    del messages


def build_definition(*capabilities: BaseCapability[None], text: str = TEXT) -> AgentDefinition[None, str]:
    """Mount the capabilities with the `read` tool and a `mem://` scheme that returns `text` for every URL."""
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(
            *capabilities,
            HandlerCapability(schemes=(FakeScheme('mem', 'mem', resource=Resource(text=text)),)),
            ReadCapability[None](),
        ),
    )


def build_reader_model(
    paths: list[str], observe: Observer = ignore, *, context_window: int | None = 1_000_000
) -> FunctionModel:
    """Read the paths one per request, then answer `done`. `None` gives a model without a known context window."""

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        del info
        await observe(list(messages))
        done = sum(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        if done >= len(paths):
            yield 'done'
            return
        call = DeltaToolCall(name='read', json_args=json.dumps({'path': paths[done]}), tool_call_id=f'c{done + 1}')
        yield {0: call}

    profile = None if context_window is None else ModelProfile(context_window=context_window)
    return FunctionModel(stream_function=stream, model_name='reader', profile=profile)


def get_returns(messages: list[ModelMessage]) -> dict[str, str]:
    return {
        part.tool_call_id: str(part.content)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }


def get_payloads(events: list[object]) -> list[dict[str, JsonValue]]:
    return [
        event.payload
        for event in events
        if isinstance(event, CapabilityEvent)
        and event.event == 'context_pruning.applied'
        and isinstance(event.payload, dict)
    ]
