from typing import Any

from ovid_core.messages.models import AgentMessage
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.contracts import AgentRegistration
from ovid_core.sessions.hooks import SessionContext
from ovid_core.sessions.runner import SessionHookRunner


class _ServerSessions:
    """Start each conversation of a registration one time in this process, and stop all of them on close."""

    def __init__(self, *, timeout_seconds: float) -> None:
        self._timeout_seconds = timeout_seconds
        self._runners: dict[str, SessionHookRunner] = {}
        self._started: dict[tuple[str, ConversationId], SessionContext] = {}

    async def start(
        self,
        registration: AgentRegistration[Any, Any],
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
    ) -> None:
        key = (registration.id, conversation_id)
        if not registration.session_hooks or key in self._started:
            return

        runner = self._runners.setdefault(
            registration.id, SessionHookRunner(registration.session_hooks, timeout_seconds=self._timeout_seconds)
        )
        context = SessionContext(
            agent_id=registration.id,
            conversation_id=conversation_id,
            messages=messages,
            services=registration.session_services,
        )
        self._started[key] = context
        await runner.on_session_start(context)

    async def close(self) -> None:
        started = tuple(self._started.values())
        self._started.clear()

        for context in started:
            await self._runners[context.agent_id].on_session_shutdown(context, 'server_close')
