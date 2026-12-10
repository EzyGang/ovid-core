from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import Field, JsonValue, NonNegativeInt, PositiveInt

from ovid_core.agent_runtime import OvidAgent
from ovid_core.models import BaseModel
from ovid_core.persistence import ConversationJournalStore, DeferredToolRequestStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.tools.models import ToolResult
from ovid_core.usage.models import Usage


type ChildRunOutcome = Literal['completed', 'failed', 'timeout', 'budget']


class ChildRunStore(ConversationJournalStore, DeferredToolRequestStore, Protocol):
    pass


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildProfile[Deps]:
    """The child receives the deps of the parent run."""

    name: str
    description: str
    agent: OvidAgent[Deps, str]
    limits: AgentUsageLimits
    timeout_seconds: float = 1_800


class TaskArgs(BaseModel):
    profile: str = Field(description='Name of the child profile.')
    prompt: str = Field(min_length=1, description='Complete task. The child does not see this conversation.')
    resume: str | None = Field(default=None, description='Child conversation ID of an earlier task to continue.')


class _ChildRunIdentity(BaseModel):
    child_conversation_id: ConversationId
    child_run_id: RunId
    profile: str


class _ChildRunEnd(BaseModel):
    outcome: ChildRunOutcome
    usage: Usage
    duration_ms: NonNegativeInt


class ChildRunMetadata(_ChildRunEnd, _ChildRunIdentity):
    pass


class ChildRunResult(ToolResult):
    """The output text of the child as `content`, and the dumped `ChildRunMetadata` as `metadata`."""

    content: str


class ChildRunStarted(_ChildRunIdentity):
    depth: PositiveInt
    prompt: str


class ChildRunFinished(_ChildRunEnd):
    output: str


class ChildPendingCall(BaseModel):
    tool_name: str
    arguments: dict[str, JsonValue]
    reason: str | None


class ChildApproval(BaseModel):
    """The `child_run` value of the approval metadata of a `task` call."""

    child_conversation_id: ConversationId
    summary: str
    calls: tuple[ChildPendingCall, ...]
