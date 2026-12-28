from collections.abc import Awaitable, Callable
from typing import Any

from ovid_core.messages.models import AgentMessage
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.server.contracts import AgentRegistration
from ovid_core.sessions.hooks import ForkDecision, ForkRequest, RunEnd, SessionContext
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
        *,
        lost_runs: tuple[RunId, ...],
    ) -> None:
        key = (registration.id, conversation_id)
        if registration.session_hooks and key not in self._started:
            context = self._build_context(registration, conversation_id, messages)
            self._started[key] = context
            await self._build_runner(registration).handle_session_start(context)
        for run_id in lost_runs:
            await self.handle_run_end(registration, conversation_id, RunEnd(run_id=run_id, outcome='lost'))

    async def handle_run_end(
        self,
        registration: AgentRegistration[Any, Any],
        conversation_id: ConversationId,
        end: RunEnd,
        *,
        messages: tuple[AgentMessage, ...] = (),
    ) -> None:
        """`messages` is the history for a session that did not start in this process."""
        context = self._started.get((registration.id, conversation_id)) or self._build_context(
            registration, conversation_id, messages
        )
        await self._build_runner(registration).handle_run_end(context, end)

    async def fork[Result](
        self,
        registration: AgentRegistration[Any, Any],
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        request: ForkRequest,
        *,
        fork: Callable[[ForkRequest], Awaitable[Result]],
    ) -> Result | ForkDecision:
        context = self._build_context(registration, conversation_id, messages)

        return await self._build_runner(registration).fork(context, request, fork=fork)

    def _build_runner(self, registration: AgentRegistration[Any, Any]) -> SessionHookRunner:
        return self._runners.setdefault(
            registration.id, SessionHookRunner(registration.session_hooks, timeout_seconds=self._timeout_seconds)
        )

    def _build_context(
        self,
        registration: AgentRegistration[Any, Any],
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
    ) -> SessionContext:
        return SessionContext(
            agent_id=registration.id,
            conversation_id=conversation_id,
            messages=messages,
            services=registration.session_services,
        )

    async def close(self) -> None:
        started = tuple(self._started.values())
        self._started.clear()

        for context in started:
            await self._runners[context.agent_id].handle_session_shutdown(context, 'server_close')
