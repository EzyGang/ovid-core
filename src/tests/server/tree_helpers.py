from typing import Any

from ovid_core import InMemoryConversationStore
from ovid_core.identifiers import EntryId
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
