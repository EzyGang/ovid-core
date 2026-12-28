from collections.abc import Awaitable, Callable, Mapping

from pydantic import JsonValue

from ovid_core.adapters.pydantic_ai.scripted import build_scripted_runtime
from ovid_core.config.models import ModelConfig
from ovid_core.errors import AgentRunError
from ovid_core.messages.models import AgentMessage, TextPart, ToolCallPart
from ovid_core.routing.models import ModelCapabilities, ModelHandle


type ToolCallStep = tuple[str, dict[str, JsonValue]] | tuple[str, dict[str, JsonValue], str]
type ResponseStep = str | ToolCallStep | list[str | ToolCallStep]
type ModelStep = ResponseStep | Callable[[tuple[AgentMessage, ...]], ResponseStep | Awaitable[ResponseStep]]


class ScriptedModel:
    """A model without a provider. It answers each model request with its next step.

    A step is a text, or a tool call as `(name, arguments)` or `(name, arguments, tool_call_id)`.
    A list of texts and tool calls is one response with several parts.
    A function gets the messages of the request and returns the step. An async function can hold the response.
    A tool call without an ID gets `call-1`, `call-2` and so on, in the order of all tool calls of this model.

    Pass the instance as the `model_factory` of an `AgentFactory`. It then answers for each configured model.
    `models` gives a model ID of the configuration its own scripted model, for example the model of a child agent.
    `requests`, `visible_tools` and `instructions` have one item for each model request.
    A request without a step raises `AgentRunError`.
    """

    def __init__(
        self,
        *steps: ModelStep,
        context_window: int | None = None,
        models: Mapping[str, ScriptedModel] | None = None,
    ) -> None:
        self._models = models or {}
        self._steps = iter(steps)
        self._context_window = context_window
        self._tool_calls = 0
        self.requests: list[tuple[AgentMessage, ...]] = []
        self.visible_tools: list[frozenset[str]] = []
        self.instructions: list[str | None] = []

    async def build(self, *, model_id: str, config: ModelConfig) -> ModelHandle:
        if model_id in self._models:
            return await self._models[model_id].build(model_id=model_id, config=config)

        return ModelHandle(
            model_id=model_id,
            model_name=config.model,
            capabilities=ModelCapabilities(
                tools=True,
                json_schema_output=True,
                json_object_output=True,
                image_output=False,
                thinking=False,
                image_input=config.image_input is not False,
            ),
            runtime=build_scripted_runtime(self._respond, model_name=config.model, context_window=self._context_window),
            context_window=self._context_window,
        )

    async def _respond(
        self, messages: tuple[AgentMessage, ...], visible_tools: frozenset[str], instructions: str | None
    ) -> tuple[TextPart | ToolCallPart, ...]:
        self.requests.append(messages)
        self.visible_tools.append(visible_tools)
        self.instructions.append(instructions)
        step = next(self._steps, None)
        if step is None:
            raise AgentRunError(f'The scripted model has no step for model request {len(self.requests)}')
        if not isinstance(step, str | tuple | list):
            answer = step(messages)
            step = answer if isinstance(answer, str | tuple | list) else await answer

        return tuple(self._build_part(item) for item in (step if isinstance(step, list) else [step]))

    def _build_part(self, item: str | ToolCallStep) -> TextPart | ToolCallPart:
        if isinstance(item, str):
            return TextPart(content=item)

        self._tool_calls += 1
        tool_call_id = item[2] if len(item) == 3 else f'call-{self._tool_calls}'

        return ToolCallPart(tool_name=item[0], arguments=item[1], tool_call_id=tool_call_id)
