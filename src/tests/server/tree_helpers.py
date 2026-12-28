from typing import Any

from ovid_core import InMemoryConversationStore
from ovid_core.conversation_tree import ConversationTree
from ovid_core.identifiers import EntryId
from ovid_core.messages.models import AgentMessage
from ovid_core.persistence import ConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRegistration, AgentRunRequest, AuthorizationResult, RequestContext, ServerConfig
from ovid_core.server.runtime import _AgentServerRuntime


CONTEXT = RequestContext(method='TEST', path='/tree', request_id='tree')


async def allow_all(_: RequestContext, __: str) -> AuthorizationResult:
    return AuthorizationResult(allowed=True, principal='tree-user')


def build_tree_runtime(
    registration: AgentRegistration[Any, Any], store: ConversationStore | None, *, config: ServerConfig = ServerConfig()
) -> _AgentServerRuntime:
    return _AgentServerRuntime(agents=(registration,), authorize=allow_all, config=config, store=store)


async def run(runtime: _AgentServerRuntime, request: AgentRunRequest) -> None:
    async with runtime.stream('writer', request, CONTEXT) as stream:
        async for _ in stream:
            pass


def build_prompt_request(
    text: str, conversation_id: ConversationId, client_request_id: str | None = None
) -> AgentRunRequest:
    return AgentRunRequest(prompt=text, conversation_id=conversation_id, client_request_id=client_request_id)


async def load_entry_ids(store: InMemoryConversationStore, conversation_id: ConversationId) -> list[EntryId]:
    return [entry.id for entry in (await store.load_tree(conversation_id)).entries]


class TreeOnlyStore:
    """A tree store without a journal and without deferred records."""

    def __init__(self) -> None:
        self._store = InMemoryConversationStore()

    async def load(self, conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
        return await self._store.load(conversation_id)

    async def append(self, conversation_id: ConversationId, messages: tuple[AgentMessage, ...]) -> None:
        await self._store.append(conversation_id, messages)

    async def commit(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        history: tuple[AgentMessage, ...],
    ) -> None:
        await self._store.commit(conversation_id, messages, history)

    async def load_tree(self, conversation_id: ConversationId) -> ConversationTree:
        return await self._store.load_tree(conversation_id)

    async def move_leaf(self, conversation_id: ConversationId, leaf_id: EntryId | None) -> None:
        await self._store.move_leaf(conversation_id, leaf_id)

    async def fork(
        self, conversation_id: ConversationId, entry_id: EntryId | None, *, new_conversation_id: ConversationId
    ) -> None:
        await self._store.fork(conversation_id, entry_id, new_conversation_id=new_conversation_id)
