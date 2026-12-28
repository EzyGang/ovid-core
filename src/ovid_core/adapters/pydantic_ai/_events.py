from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import JsonValue
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.messages import CapabilityEvent, CustomEvent, FinishReason
from pydantic_ai.settings import ThinkingLevel

from ovid_core.adapters.pydantic_ai._user_content import convert_enqueue_content_to_pydantic
from ovid_core.messages.content import UserContent
from ovid_core.messages.redaction import redact_user_content
from ovid_core.redaction import SecretRedactor
from ovid_core.tools.base import EnqueuePriority
from ovid_core.usage.models import RequestUsage, Usage


@dataclass(kw_only=True)
class _ToolProgressFields:
    message: str
    progress: float | None = None
    detail: JsonValue = None


@dataclass(kw_only=True)
class _ToolEventFields:
    event: str
    payload: JsonValue = None
    owner_capability_id: str | None = None


@dataclass(kw_only=True)
class OvidToolProgress(_ToolProgressFields, CustomEvent, name='ovid_tool_progress'):
    pass


@dataclass(kw_only=True)
class OvidCapabilityToolProgress(_ToolProgressFields, CapabilityEvent, namespace='ovid', name='tool_progress'):
    pass


@dataclass(kw_only=True)
class OvidToolEvent(_ToolEventFields, CustomEvent, name='ovid_tool_event'):
    pass


@dataclass(kw_only=True)
class OvidCapabilityToolEvent(_ToolEventFields, CapabilityEvent, namespace='ovid', name='tool_event'):
    pass


@dataclass(kw_only=True)
class OvidProviderRetry(CapabilityEvent, namespace='ovid', name='provider_retry', dispatch='immediate'):
    attempt: int
    delay_seconds: float
    failure_kind: str
    cycle: int | None = None


type PromptPrefixPiece = Literal['model', 'tools', 'instructions', 'message']


@dataclass(kw_only=True)
class OvidPromptPrefixChanged(CapabilityEvent, namespace='ovid', name='prompt_prefix_changed'):
    step: int
    piece: PromptPrefixPiece
    message_index: int | None
    role: str | None
    input_tokens: int
    cache_read_tokens: int


@dataclass(kw_only=True)
class OvidOutputLimitRecovery(CapabilityEvent, namespace='ovid', name='output_limit_recovery'):
    finish_reason: FinishReason
    effort: ThinkingLevel | None


@dataclass(kw_only=True)
class OvidUsageUpdate(CapabilityEvent, namespace='ovid', name='usage_update'):
    usage: Usage
    request_usage: RequestUsage


@dataclass(kw_only=True)
class CompactionStartedEvent(CapabilityEvent, namespace='compaction', name='started'):
    messages: int
    tokens: int


@dataclass(kw_only=True)
class CompactionCompletedEvent(CapabilityEvent, namespace='compaction', name='completed'):
    tokens: int
    usage: Usage


@dataclass(frozen=True, slots=True)
class PydanticAIToolEvents[Deps]:
    """Emit Ovid tool events into the stream of the run that executes the tool.

    Pydantic AI accepts only a `CapabilityEvent` from a tool whose `ToolDefinition.capability_id` names a run
    capability, and only a `CustomEvent` from every other tool.
    """

    ctx: PydanticRunContext[Deps]
    capability_id: str | None
    deferred_capability_id: str | None
    redactor: SecretRedactor

    async def report_progress(self, message: str, *, progress: float | None = None, data: JsonValue = None) -> None:
        event_type = OvidCapabilityToolProgress if self._capability_owned else OvidToolProgress
        await self.ctx.emit(event_type(message=message, progress=progress, detail=data))

    async def emit(self, event: str, payload: JsonValue) -> None:
        event_type = OvidCapabilityToolEvent if self._capability_owned else OvidToolEvent
        await self.ctx.emit(event_type(event=event, payload=payload, owner_capability_id=self.capability_id))

    def enqueue(self, content: str | Sequence[UserContent], *, priority: EnqueuePriority) -> str | None:
        redacted = redact_user_content(content, self.redactor)

        return self.ctx.enqueue(*convert_enqueue_content_to_pydantic(redacted), priority=priority)

    @property
    def _capability_owned(self) -> bool:
        return self.deferred_capability_id is not None and self.deferred_capability_id in self.ctx.capabilities
