from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from ovid_core.relay.contracts import RelayConnection, RelayDeliveryHandler, RelayDisposition
from ovid_core.relay.errors import RelayCapacityError, RelayUnavailableError
from ovid_core.relay.models import RelayAddress, RelayContact, RelayIdentity, RelayMessage, RelayMessageId, RelayReceipt


if TYPE_CHECKING:
    from ovid_core.relay.memory import InMemoryRelay


@dataclass(eq=False, frozen=True, slots=True)
class _Waiter:
    future: asyncio.Future[RelayMessage]
    sender: RelayAddress | None
    reply_to: RelayMessageId | None

    def matches(self, message: RelayMessage) -> bool:
        sender_matches = self.sender is None or message.sender == self.sender
        reply_matches = self.reply_to is None or message.reply_to == self.reply_to

        return sender_matches and reply_matches


class InMemoryRelayConnection(RelayConnection):
    """One address of a relay, with the messages that its application did not take yet."""

    def __init__(self, *, relay: InMemoryRelay, identity: RelayIdentity) -> None:
        self._relay = relay
        self._identity = identity
        self._closed = False
        self._messages: list[RelayMessage] = []
        self._waiters: list[_Waiter] = []
        self._delivery_handler: RelayDeliveryHandler | None = None
        self._delivery_lock = asyncio.Lock()
        self._scheduled: set[RelayMessageId] = set()
        # The delivery handler has these messages now, so no other reader can take them.
        self._reserved: set[RelayMessageId] = set()

    @property
    def identity(self) -> RelayIdentity:
        return self._identity

    def set_delivery_handler(self, handler: RelayDeliveryHandler | None) -> None:
        self._ensure_available()
        self._delivery_handler = handler
        if handler is not None:
            for message in self._messages:
                self._schedule_delivery(message)

    async def send(
        self,
        recipient: RelayAddress,
        content: str,
        reply_to: RelayMessageId | None = None,
    ) -> RelayReceipt:
        self._ensure_available()
        message = RelayMessage(
            id=RelayMessageId.new(),
            sender=self.identity.address,
            recipient=recipient,
            content=content,
            sent_at=datetime.now(UTC),
            reply_to=reply_to,
        )
        self._relay._get_connection(recipient)._accept(message)

        return RelayReceipt(message_id=message.id, recipient=recipient, accepted_at=datetime.now(UTC))

    async def wait(
        self,
        sender: RelayAddress | None = None,
        reply_to: RelayMessageId | None = None,
        timeout_seconds: float | None = None,
    ) -> RelayMessage | None:
        self._ensure_available()
        waiter = _Waiter(future=asyncio.get_running_loop().create_future(), sender=sender, reply_to=reply_to)
        message = self._take_message(waiter)
        if message is not None or timeout_seconds == 0:
            return message

        self._waiters.append(waiter)
        try:
            return await asyncio.wait_for(waiter.future, timeout=timeout_seconds)
        except TimeoutError:
            return None
        finally:
            if waiter in self._waiters:
                self._waiters.remove(waiter)

    async def read_pending(self, retain: bool = False) -> tuple[RelayMessage, ...]:
        self._ensure_available()
        messages = tuple(message for message in self._messages if message.id not in self._reserved)
        if not retain:
            self._messages = [message for message in self._messages if message.id in self._reserved]

        return messages

    async def list_contacts(self) -> tuple[RelayContact, ...]:
        self._ensure_available()
        return tuple(
            RelayContact(address=address, display_name=connection.identity.display_name)
            for address, connection in self._relay._connections.items()
            if connection is not self
        )

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True
        del self._relay._connections[self.identity.address]
        for waiter in self._waiters:
            if not waiter.future.done():
                waiter.future.set_exception(self._build_unavailable_error())

    def _ensure_available(self) -> None:
        if self._closed:
            raise self._build_unavailable_error()

    def _build_unavailable_error(self) -> RelayUnavailableError:
        return RelayUnavailableError(f'Relay connection is unavailable: {self.identity.address}')

    def _accept(self, message: RelayMessage) -> None:
        for waiter in self._waiters:
            # A cancelled waiter stays in the list until its task runs again. It must not swallow the message.
            if not waiter.future.done() and waiter.matches(message):
                waiter.future.set_result(message)
                return

        if len(self._messages) >= self._relay._capacity:
            raise RelayCapacityError(f'Relay mailbox is full: {self.identity.address}')

        self._messages.append(message)
        if self._delivery_handler is not None:
            self._schedule_delivery(message)

    def _take_message(self, waiter: _Waiter) -> RelayMessage | None:
        for index, message in enumerate(self._messages):
            if message.id not in self._reserved and waiter.matches(message):
                return self._messages.pop(index)

        return None

    def _schedule_delivery(self, message: RelayMessage) -> None:
        if message.id in self._scheduled:
            return

        self._scheduled.add(message.id)
        self._relay._start_delivery(self._deliver(message))

    async def _deliver(self, message: RelayMessage) -> None:
        async with self._delivery_lock:
            handler = self._delivery_handler
            if self._closed or handler is None or message not in self._messages:
                self._scheduled.discard(message.id)
                return

            self._reserved.add(message.id)
            try:
                disposition = await handler(message)
            except Exception:
                disposition = RelayDisposition.DEFER

            if disposition is RelayDisposition.ACKNOWLEDGE:
                self._messages.remove(message)
            self._reserved.discard(message.id)
            self._scheduled.discard(message.id)
