from functools import partial

from ovid_core.models import BaseModel
from ovid_core.persistence import DeferredToolRequestStore
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.commands import ConversationArguments, build_command_handler, register_command
from ovid_core.server.contracts import CommandRegistration
from ovid_core.server.conversations import _select_open_requests
from ovid_core.tools.deferred import DeferredToolRequests


class OpenToolRequests(BaseModel):
    requests: DeferredToolRequests | None


def build_deferred_commands(store: DeferredToolRequestStore) -> tuple[CommandRegistration, ...]:
    """Build the command that gives a client the open tool calls of a conversation, for example after a restart."""
    return (
        register_command(
            command_id='deferred-calls-list',
            description='Tool calls of a conversation that wait for an answer',
            handler=build_command_handler(ConversationArguments, partial(_list_open_calls, store)),
        ),
    )


async def load_open_requests(
    store: DeferredToolRequestStore, conversation_id: ConversationId
) -> DeferredToolRequests | None:
    """Return the calls that a run with `answers` can continue, or `None` when the conversation waits for no answer."""
    record = await store.load_deferred_requests(conversation_id)
    if record is None:
        return None

    return _select_open_requests(record, await store.load(conversation_id))


async def _list_open_calls(store: DeferredToolRequestStore, arguments: ConversationArguments) -> OpenToolRequests:
    return OpenToolRequests(requests=await load_open_requests(store, arguments.conversation_id))
