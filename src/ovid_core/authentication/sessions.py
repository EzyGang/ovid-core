import asyncio
from collections import defaultdict
from dataclasses import dataclass

from pydantic import SecretStr

from ovid_core.authentication.contracts import AuthenticationFlowSession
from ovid_core.authentication.models import (
    AuthenticationInteraction,
    AuthenticationSessionId,
    AuthenticationSessionStarted,
    AuthenticationSessionUpdate,
    AuthenticationState,
    CompletedAuthenticationInteraction,
    FailedAuthenticationInteraction,
)
from ovid_core.errors import AuthenticationError


@dataclass(frozen=True, slots=True)
class _ActiveSession:
    owner: str
    session: AuthenticationFlowSession


class SignInSessions:
    """Tracks one active sign-in session for each owner, for example a provider or an MCP server.

    A start or a cancel waits until the previous one of the same owner ends.
    `states` has an entry for each owner whose last sign-in is pending or failed.
    """

    def __init__(self) -> None:
        self.states: dict[str, AuthenticationState] = {}
        self._active: dict[AuthenticationSessionId, _ActiveSession] = {}
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def start(self, owner: str, session: AuthenticationFlowSession) -> AuthenticationSessionStarted:
        """Cancel the active session of the owner, and start this one."""
        async with self._locks[owner]:
            await self._cancel_active(owner)
            try:
                interaction = await session.start()
            except BaseException:
                # A start that stops halfway can already hold the callback port.
                await session.cancel()
                raise

            session_id = AuthenticationSessionId.new()
            self._active[session_id] = _ActiveSession(owner=owner, session=session)
            self.states[owner] = 'pending'
            self._apply_interaction(session_id, interaction)

        return AuthenticationSessionStarted(session_id=session_id, interaction=interaction)

    async def poll(self, session_id: AuthenticationSessionId) -> AuthenticationSessionUpdate:
        interaction = await self._get_active(session_id).session.poll()
        self._apply_interaction(session_id, interaction)

        return AuthenticationSessionUpdate(interaction=interaction)

    async def submit(self, session_id: AuthenticationSessionId, value: SecretStr) -> AuthenticationSessionUpdate:
        interaction = await self._get_active(session_id).session.submit(value)
        self._apply_interaction(session_id, interaction)

        return AuthenticationSessionUpdate(interaction=interaction)

    async def cancel(self, session_id: AuthenticationSessionId) -> str:
        """Cancel the session and return its owner."""
        owner = self._get_active(session_id).owner
        await self.cancel_owner(owner)

        return owner

    async def cancel_owner(self, owner: str) -> None:
        async with self._locks[owner]:
            await self._cancel_active(owner)

    async def _cancel_active(self, owner: str) -> None:
        self.states.pop(owner, None)
        for session_id in [session_id for session_id, active in self._active.items() if active.owner == owner]:
            await self._active.pop(session_id).session.cancel()

    def _get_active(self, session_id: AuthenticationSessionId) -> _ActiveSession:
        active = self._active.get(session_id)
        if active is None:
            raise AuthenticationError('Authentication session is not active')

        return active

    def _apply_interaction(
        self, session_id: AuthenticationSessionId, interaction: AuthenticationInteraction | None
    ) -> None:
        if not isinstance(interaction, CompletedAuthenticationInteraction | FailedAuthenticationInteraction):
            return
        # A session that was cancelled during its poll must not change the state of its replacement.
        active = self._active.pop(session_id, None)
        if active is None:
            return

        if isinstance(interaction, FailedAuthenticationInteraction):
            self.states[active.owner] = 'failed'
        else:
            self.states.pop(active.owner, None)
