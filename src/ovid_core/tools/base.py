from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from types import TracebackType
from typing import Any, ClassVar, Literal, Protocol, Self, cast

from pydantic import JsonValue
from pydantic.json_schema import JsonSchemaMode

from ovid_core.messages.content import UserContent
from ovid_core.models import BaseModel
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.context import RunContext
from ovid_core.tools.access import CallAccess
from ovid_core.tools.models import AgentToolDescriptor, AgentToolsetDescriptor, ToolApproval, ToolEffect, ToolResult


type EnqueuePriority = Literal['asap', 'when_idle']


class ToolGrammar(BaseModel):
    syntax: Literal['lark']
    definition: str


class ToolPresentation(BaseModel):
    wire_name: str | None = None
    input_format: Literal['json', 'text'] = 'json'
    grammar: ToolGrammar | None = None


class ToolEventSink(Protocol):
    @abstractmethod
    async def report_progress(self, message: str, *, progress: float | None = None, data: JsonValue = None) -> None: ...

    @abstractmethod
    async def emit(self, event: str, payload: JsonValue) -> None: ...

    @abstractmethod
    def enqueue(self, content: str | Sequence[UserContent], *, priority: EnqueuePriority) -> str | None: ...


@dataclass(frozen=True, slots=True)
class ToolExecutionContext[Deps]:
    run: RunContext[Deps]
    tool_call_id: str
    approved: bool = False
    approval_metadata: JsonValue = None
    events: ToolEventSink | None = None
    script_call: bool = False
    redactor: SecretRedactor = field(default_factory=SecretRedactor)
    """The redactor of the agent. A tool that cuts a text uses it first, because a cut can leave a part of a secret."""

    async def report_progress(self, message: str, *, progress: float | None = None, data: JsonValue = None) -> None:
        if self.events is not None:
            await self.events.report_progress(message, progress=progress, data=data)

    async def emit(self, event: str, payload: JsonValue) -> None:
        if self.events is not None:
            await self.events.emit(event, payload)

    def enqueue(self, content: str | Sequence[UserContent], *, priority: EnqueuePriority = 'asap') -> str | None:
        """Return the `MessagesEnqueuedEvent` ID, or `None` when no run receives the content."""
        if self.events is None:
            return None

        return self.events.enqueue(content, priority=priority)


@lru_cache(maxsize=256)
def build_json_schema(model: type[BaseModel], mode: JsonSchemaMode = 'validation') -> dict[str, JsonValue]:
    """Return the shared schema of a tool type. Each model request needs it, so copy it before a change."""
    return cast(dict[str, JsonValue], model.model_json_schema(mode=mode))


class BaseTool[Deps, Args: BaseModel, Result: ToolResult](ABC):
    id: str
    description: str
    args_type: type[Args]
    result_type: type[Result]
    approval: ToolApproval = ToolApproval()
    effect: ToolEffect = ToolEffect()
    access: CallAccess = CallAccess()
    timeout_seconds: float | None = None
    defer_loading: bool = False
    presentation: ToolPresentation = ToolPresentation()
    scriptable: ClassVar[bool] = True
    # A tool that sets this returns `content=<instance>.model_dump(mode='json')` when `context.script_call` is true.
    script_result_type: ClassVar[type[BaseModel] | None] = None

    def build_descriptor(
        self,
        *,
        source: str,
        approval: ToolApproval | None = None,
    ) -> AgentToolDescriptor:
        presentation = self.presentation

        return AgentToolDescriptor(
            id=self.id,
            name=presentation.wire_name or self.id,
            description=self.description,
            parameters_json_schema=build_json_schema(self.args_type),
            approval=approval if approval is not None else self.approval,
            effect=self.effect,
            timeout_seconds=self.timeout_seconds,
            defer_loading=self.defer_loading,
            input_format=presentation.input_format,
            source=source,
        )

    def get_idempotency_key(self, arguments: Args) -> str | None:
        del arguments
        return None

    async def describe_access(self, context: ToolExecutionContext[Deps], arguments: Args) -> CallAccess:
        """Return what this call reaches, before a permission policy decides about it.

        Override it when the access depends on the arguments. A tool with the same access for each call sets `access`.
        """
        del context, arguments
        return self.access

    @abstractmethod
    async def execute(self, context: ToolExecutionContext[Deps], arguments: Args) -> Result: ...


class BaseToolset[Deps](ABC):
    id: str
    description: str | None = None
    approval: ToolApproval | None = None

    def build_descriptor(
        self,
        *,
        source: str,
        approval: ToolApproval | None = None,
    ) -> AgentToolsetDescriptor:
        return AgentToolsetDescriptor(
            id=self.id,
            description=self.description,
            dynamic=True,
            source=source,
            approval=approval if approval is not None else self.approval,
        )

    async def prepare_for_run(self, context: RunContext[Deps]) -> BaseToolset[Deps]:
        return self

    async def prepare_for_step(self, context: RunContext[Deps]) -> BaseToolset[Deps]:
        return self

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        return None

    @abstractmethod
    async def get_tools(self, context: RunContext[Deps]) -> Sequence[BaseTool[Deps, Any, Any]]: ...
