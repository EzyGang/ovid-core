from dataclasses import dataclass
from typing import Literal

from ovid_core.messages.models import AgentMessage
from ovid_core.models import BaseModel
from ovid_core.runtime.identifiers import ConversationId, EntryId
from ovid_core.services import AgentServices


type SessionShutdownReason = Literal['server_close']


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionContext:
    """Describe one session of one process. At shutdown, `messages` is the history from the session start."""

    agent_id: str
    conversation_id: ConversationId
    messages: tuple[AgentMessage, ...]
    services: AgentServices


class ForkDecision(BaseModel):
    cancel: bool = False
    reason: str | None = None


class ForkRequest(BaseModel):
    """The resolved target of a branch or a fork. `entry_id` is the leaf that the operation selects."""

    entry_id: EntryId | None
    mode: Literal['branch', 'fork']


class CompactionRequest(BaseModel):
    history: tuple[AgentMessage, ...]
    instructions: str | None = None


class CompactionDecision(BaseModel):
    cancel: bool = False
    history: tuple[AgentMessage, ...] | None = None
    instructions: str | None = None


class BaseSessionHook:
    async def handle_session_start(self, context: SessionContext) -> None:
        return None

    async def handle_session_shutdown(self, context: SessionContext, reason: SessionShutdownReason) -> None:
        return None

    async def handle_before_fork(self, context: SessionContext, request: ForkRequest) -> ForkDecision | None:
        return None

    async def handle_before_compact(
        self, context: SessionContext, request: CompactionRequest
    ) -> CompactionDecision | None:
        return None

    async def handle_after_compact(self, context: SessionContext, request: CompactionRequest) -> None:
        return None

    async def handle_compact_failed(
        self, context: SessionContext, request: CompactionRequest, error: Exception
    ) -> None:
        return None
