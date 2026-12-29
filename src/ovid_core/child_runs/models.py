from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, Protocol, Self, runtime_checkable

from pydantic import Field, JsonValue, NonNegativeInt, PositiveInt
from pydantic_core import from_json

from ovid_core.agent_runtime import OvidAgent
from ovid_core.journal import RunEndOutcome
from ovid_core.messages.arguments import cut_strings
from ovid_core.models import BaseModel
from ovid_core.persistence import ConversationJournalStore, DeferredToolRequestStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.relay import RelayAddress, RelayMessageId
from ovid_core.runtime.events import ToolCallEvent
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.tools.models import ToolResult
from ovid_core.usage.models import Usage


type ChildRunOutcome = RunEndOutcome | Literal['started']
type BackgroundChildState = Literal['running'] | RunEndOutcome

PREVIEW_CHARS = 4_096
PROMPT_CHARS = 200


@runtime_checkable
class ChildRunStore(ConversationJournalStore, DeferredToolRequestStore, Protocol):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildProfile[Deps]:
    """The child receives the deps of the parent run."""

    name: str
    description: str
    agent: OvidAgent[Deps, str]
    limits: AgentUsageLimits = AgentUsageLimits()
    timeout_seconds: float | None = 1_800


class TaskArgs(BaseModel):
    profile: str = Field(description='Name of the child profile.')
    title: str | None = Field(
        default=None,
        description=(
            'Title of 3 to 8 words that the user sees in the list of agents. Always give one. '
            'Name what this task does, so the user can tell it from the other tasks.'
        ),
    )
    prompt: str = Field(min_length=1, description='Complete task. The child does not see this conversation.')
    resume: str | None = Field(default=None, description='Child conversation ID of an earlier task to continue.')


class BackgroundTaskArgs(TaskArgs):
    background: bool = Field(
        default=False,
        description=(
            'Return at once and run the child in the background. '
            'One report arrives when this task and the other background tasks of the same response have ended.'
        ),
    )


class _ChildRunIdentity(BaseModel):
    child_conversation_id: ConversationId
    child_run_id: RunId
    profile: str
    title: str | None = None


class _ChildRunEnd(BaseModel):
    outcome: ChildRunOutcome
    usage: Usage
    duration_ms: NonNegativeInt


class ChildRunMetadata(_ChildRunEnd, _ChildRunIdentity):
    background: bool = False


class ChildRunResult(ToolResult):
    """The output text of the child as `content`, and the dumped `ChildRunMetadata` as `metadata`."""

    content: str


class ChildRunStarted(_ChildRunIdentity):
    depth: PositiveInt
    prompt: str
    background: bool = False


class ChildRunFinished(_ChildRunEnd):
    output: str


class _ChildToolCall(BaseModel):
    tool_name: str
    arguments: dict[str, JsonValue]


class ChildRecentCall(_ChildToolCall):
    """A tool call in a background event. Each string value of `arguments` has at most 200 characters."""

    @classmethod
    def from_event(cls, event: ToolCallEvent, *, redact: Callable[[str], str]) -> Self:
        try:
            arguments = from_json(event.arguments) if isinstance(event.arguments, str) else event.arguments
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            arguments = {}

        return cls(
            tool_name=event.tool_name,
            arguments={
                redact(key): cut_strings(value, max_chars=200, redact=redact) for key, value in arguments.items()
            },
        )


class _BackgroundChildActivity(BaseModel):
    child_conversation_id: ConversationId
    recent_calls: tuple[ChildRecentCall, ...]


class BackgroundChildFinished(_BackgroundChildActivity, ChildRunFinished):
    """`reason` tells why the application cancelled the child."""

    profile: str
    reason: str | None = None


class ChildRunProgress(_BackgroundChildActivity):
    state: BackgroundChildState
    usage: Usage
    tool_calls: NonNegativeInt
    last_tool: str | None


class ChildReportQueued(BaseModel):
    child_conversation_id: ConversationId


class ChildMessageSent(BaseModel):
    """The sender or the recipient is the child. The other one is `main`."""

    child_conversation_id: ConversationId
    message_id: RelayMessageId
    sender: RelayAddress
    recipient: RelayAddress
    text: str
    reply_to: RelayMessageId | None


class BackgroundChildRecord(BaseModel):
    """A record that the service rebuilt after a restart has no start and end times."""

    child_conversation_id: ConversationId
    parent_conversation_id: ConversationId
    parent_run_id: RunId | None
    profile: str
    title: str | None
    prompt: str
    state: BackgroundChildState
    usage: Usage
    tool_calls: NonNegativeInt
    last_tool: str | None
    started_at: datetime | None
    ended_at: datetime | None

    def get_elapsed_seconds(self) -> float | None:
        if self.started_at is None:
            return None
        return ((self.ended_at or datetime.now(UTC)) - self.started_at).total_seconds()


class ChildPendingCall(_ChildToolCall):
    reason: str | None
    metadata: dict[str, JsonValue] | None = None


class ChildApproval(BaseModel):
    """The `child_run` value of the approval metadata of a `task` call."""

    child_conversation_id: ConversationId
    summary: str
    calls: tuple[ChildPendingCall, ...]
