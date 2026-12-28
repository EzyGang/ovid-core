from pydantic import SecretStr

from ovid_core.authentication.models import (
    AuthenticationSessionId,
    AuthenticationSessionStarted,
    AuthenticationSessionUpdate,
    AuthenticationStatus,
)
from ovid_core.authentication.registry import ProviderRegistry
from ovid_core.authentication.sessions import SignInSessions
from ovid_core.routing import ModelSelectionOptions


class AuthenticationService:
    """Sign a user in to the providers of a registry, with one active sign-in session for each provider."""

    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry
        self._sessions = SignInSessions()

    async def get_status(self) -> AuthenticationStatus:
        return await self._registry.get_status(self._sessions.states)

    async def is_connected(self, provider_id: str) -> bool:
        return await self._registry.get_provider(provider_id).is_connected()

    async def get_model_options(self) -> ModelSelectionOptions:
        return await self._registry.get_model_options()

    async def start(self, provider_id: str, flow_id: str) -> AuthenticationSessionStarted:
        session = await self._registry.get_provider(provider_id).create_session(flow_id)
        return await self._sessions.start(provider_id, session)

    async def poll(self, session_id: AuthenticationSessionId) -> AuthenticationSessionUpdate:
        return await self._sessions.poll(session_id)

    async def submit(self, session_id: AuthenticationSessionId, value: SecretStr) -> AuthenticationSessionUpdate:
        return await self._sessions.submit(session_id, value)

    async def cancel(self, session_id: AuthenticationSessionId) -> AuthenticationStatus:
        await self._sessions.cancel(session_id)
        return await self.get_status()

    async def disconnect(self, provider_id: str) -> AuthenticationStatus:
        await self._sessions.cancel_owner(provider_id)
        await self._registry.get_provider(provider_id).disconnect()
        return await self.get_status()
