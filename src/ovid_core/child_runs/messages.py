from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from typing import Any

from ovid_core.agent_runtime import AgentStream
from ovid_core.errors import RunNotActiveError
from ovid_core.relay import (
    InMemoryRelay,
    InMemoryRelayConnection,
    RelayAddress,
    RelayConnection,
    RelayDisposition,
    RelayIdentity,
    RelayMessage,
    RelayMessageId,
)
from ovid_core.runtime.events import MessagesEnqueuedEvent
from ovid_core.runtime.identifiers import ConversationId


MAIN_ADDRESS = RelayAddress('main')


class ChildInbox:
    """The messages from the parent to one background child, from its start to its end."""

    def __init__(self, connection: InMemoryRelayConnection) -> None:
        self.connection = connection
        self._steered: set[str] = set()

    @property
    def has_steered_messages(self) -> bool:
        return bool(self._steered)

    @contextmanager
    def attach(self, stream: AgentStream[Any]) -> Generator[None]:
        """Steer the messages into the stream. Without a stream, the relay keeps them for the next stream."""
        self.connection.set_delivery_handler(partial(self._steer, stream))
        try:
            yield
        finally:
            self.connection.set_delivery_handler(None)

    async def _steer(self, stream: AgentStream[Any], message: RelayMessage) -> RelayDisposition:
        text = format_message(
            message.content, message_id=message.id, reply_to=message.reply_to, sender='main', address=MAIN_ADDRESS
        )
        try:
            self._steered.add(stream.steer(text))
        except RunNotActiveError:
            return RelayDisposition.DEFER

        return RelayDisposition.ACKNOWLEDGE

    def mark_read(self, event: MessagesEnqueuedEvent) -> None:
        self._steered.discard(event.enqueue_id)

    async def close(self) -> int:
        """Release the address, and return the number of messages that no model request took."""
        pending = await self.connection.read_pending()
        self.connection.close()

        return len(pending) + len(self._steered)


class ParentRelays:
    """Each parent conversation has its own relay network, so a parent cannot reach the children of another parent."""

    def __init__(self) -> None:
        self._relays: dict[ConversationId, tuple[InMemoryRelay, RelayConnection]] = {}

    def get_parent_connection(self, parent: ConversationId) -> RelayConnection:
        return self._open_relay(parent)[1]

    def open_inbox(self, parent: ConversationId, child: ConversationId, *, profile: str) -> ChildInbox:
        relay, _ = self._open_relay(parent)
        identity = RelayIdentity(address=RelayAddress(str(child)), display_name=profile)

        return ChildInbox(relay.create_connection(identity))

    def _open_relay(self, parent: ConversationId) -> tuple[InMemoryRelay, RelayConnection]:
        if parent not in self._relays:
            relay = InMemoryRelay()
            connection = relay.create_connection(RelayIdentity(address=MAIN_ADDRESS, display_name='main'))
            self._relays[parent] = relay, connection

        return self._relays[parent]


def format_message(
    content: str, *, message_id: RelayMessageId, reply_to: RelayMessageId | None, sender: str, address: RelayAddress
) -> str:
    answered = '' if reply_to is None else f', in reply to {reply_to}'

    return (
        f'Message {message_id} from {sender}{answered}:\n\n{content}\n\n'
        f'If an answer is necessary, call relay_send with to "{address}" and reply_to "{message_id}".'
    )
