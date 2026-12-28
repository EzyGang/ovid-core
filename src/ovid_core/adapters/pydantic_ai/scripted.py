import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage
from pydantic_ai_harness.compaction import estimate_token_count

from ovid_core.adapters.pydantic_ai._response_parts import convert_response_part_to_pydantic
from ovid_core.adapters.pydantic_ai.messages import convert_message_from_pydantic
from ovid_core.messages.models import AgentMessage, TextPart, ToolCallPart
from ovid_core.routing.models import ModelRuntime


type ScriptedResponder = Callable[
    [tuple[AgentMessage, ...], frozenset[str], str | None], Awaitable[tuple[TextPart | ToolCallPart, ...]]
]


class _ScriptedRuntime(FunctionModel):
    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as response:
            # The base class reports the same input for each history, so compaction would never start.
            response._usage = RequestUsage(input_tokens=estimate_token_count(messages))
            yield response


def build_scripted_runtime(respond: ScriptedResponder, *, model_name: str, context_window: int | None) -> ModelRuntime:
    """Ask `respond` with the messages, the visible tool names and the instructions of each model request."""

    async def request_parts(messages: list[ModelMessage], info: AgentInfo) -> tuple[TextPart | ToolCallPart, ...]:
        history = tuple(convert_message_from_pydantic(message) for message in messages)
        return await respond(history, frozenset(tool.name for tool in info.function_tools), info.instructions)

    async def request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        parts = await request_parts(messages, info)
        response = ModelResponse(parts=[convert_response_part_to_pydantic(part) for part in parts])
        response.usage = RequestUsage(
            input_tokens=estimate_token_count(messages), output_tokens=estimate_token_count([response])
        )
        return response

    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        for index, part in enumerate(await request_parts(messages, info)):
            if isinstance(part, TextPart):
                yield part.content
                continue

            arguments = json.dumps(part.arguments)
            yield {index: DeltaToolCall(name=part.tool_name, json_args=arguments, tool_call_id=part.tool_call_id)}

    return _ScriptedRuntime(
        function=request,
        stream_function=stream,
        model_name=model_name,
        profile=ModelProfile(
            supports_json_schema_output=True, supports_json_object_output=True, context_window=context_window
        ),
    )
