from ovid_core.messages import AgentMessage, UserPromptPart
from ovid_core.runtime import ConversationId
from ovid_core.services import AgentServices
from ovid_core.sessions import (
    BaseSessionHook,
    CompactionDecision,
    CompactionRequest,
    ForkDecision,
    ForkRequest,
    SessionContext,
    SessionShutdownReason,
)


def build_prompt(content: str) -> AgentMessage:
    return AgentMessage(role='request', parts=(UserPromptPart(content=content),))


def build_session_context(*messages: AgentMessage) -> SessionContext:
    return SessionContext(
        agent_id='writer',
        conversation_id=ConversationId.new(),
        messages=messages,
        services=AgentServices(),
    )


class RecordingSessionHook(BaseSessionHook):
    """Record each call as `<name>:<event>`, return the configured decisions, and fail in the named phases."""

    def __init__(
        self,
        name: str,
        events: list[str],
        *,
        compaction: CompactionDecision | None = None,
        fork: ForkDecision | None = None,
        failing: frozenset[str] = frozenset(),
    ) -> None:
        self.name = name
        self.events = events
        self.compaction = compaction
        self.fork = fork
        self.failing = failing
        self.contexts: list[SessionContext] = []

    async def handle_session_start(self, context: SessionContext) -> None:
        self.contexts.append(context)
        self._record('start', str(len(context.messages)))

    async def handle_session_shutdown(self, context: SessionContext, reason: SessionShutdownReason) -> None:
        self._record('shutdown', reason)

    async def handle_before_fork(self, context: SessionContext, request: ForkRequest) -> ForkDecision | None:
        self._record('before_fork', f'{request.mode}:{request.entry_id}')
        return self.fork

    async def handle_before_compact(
        self, context: SessionContext, request: CompactionRequest
    ) -> CompactionDecision | None:
        self._record('before_compact', _describe(request))
        return self.compaction

    async def handle_after_compact(self, context: SessionContext, request: CompactionRequest) -> None:
        self._record('after_compact', _describe(request))

    async def handle_compact_failed(
        self, context: SessionContext, request: CompactionRequest, error: Exception
    ) -> None:
        self._record('compact_failed', str(error))

    def _record(self, phase: str, detail: str) -> None:
        self.events.append(f'{self.name}:{phase}:{detail}')
        if phase in self.failing:
            raise RuntimeError(f'{self.name} broke')


def _describe(request: CompactionRequest) -> str:
    contents = ','.join(
        str(part.content) for message in request.history for part in message.parts if isinstance(part, UserPromptPart)
    )
    return f'{contents}|{request.instructions}'
