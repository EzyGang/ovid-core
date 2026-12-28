from dataclasses import dataclass

import pytest

from ovid_core.capabilities import CapabilityContributions
from ovid_core.conversation_state import (
    CONVERSATION_STATE_SERVICE_KEY,
    ConversationStateStore,
    InMemoryConversationStateStore,
)
from ovid_core.plugins import ServiceCapability
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.services import AgentServiceBinding, AgentServiceCompatibilityError, AgentServiceRef, AgentServices


@dataclass(frozen=True, slots=True, kw_only=True)
class NotesCapability(ServiceCapability[None, ConversationStateStore]):
    id: str = 'acme.notes'

    def _get_service_ref(self) -> AgentServiceRef[ConversationStateStore]:
        return AgentServiceRef(key=CONVERSATION_STATE_SERVICE_KEY)

    def _get_required_features(self) -> frozenset[str]:
        return frozenset()

    def _contribute(self, service: ConversationStateStore, /) -> CapabilityContributions[None]:
        return CapabilityContributions(instructions=(type(service).__name__,))


async def test_capability_resolves_state_store_by_service_key() -> None:
    store = InMemoryConversationStateStore()
    ref = AgentServiceRef(key=CONVERSATION_STATE_SERVICE_KEY)
    services = AgentServices((AgentServiceBinding(ref=ref, value=store, provider='app'),))
    conversation_id = ConversationId.new()

    bound = NotesCapability().bind(services)
    revision = await services.resolve(ref).save(conversation_id, 'acme.notes', ['note'], expected_revision=None)

    assert bound.contributions.instructions == ('InMemoryConversationStateStore',)
    assert await store.load(conversation_id, 'acme.notes') == (['note'], revision)


def test_state_service_key_rejects_values_that_are_not_state_stores() -> None:
    ref = AgentServiceRef(key=CONVERSATION_STATE_SERVICE_KEY)

    with pytest.raises(AgentServiceCompatibilityError, match='incompatible value type'):
        AgentServices((AgentServiceBinding(ref=ref, value=object(), provider='app'),))
