import asyncio
from collections.abc import Coroutine
from typing import Any

from ovid_core.relay.connection import InMemoryRelayConnection
from ovid_core.relay.contracts import RelayDeliveryHandler
from ovid_core.relay.errors import RelayAddressInUseError, UnknownRelayRecipientError
from ovid_core.relay.models import RelayAddress, RelayIdentity


class InMemoryRelay:
    """The open connections of one process. Each connection keeps its own messages, up to `capacity`."""

    def __init__(self, *, capacity: int = 100) -> None:
        if capacity < 1:
            raise ValueError('Relay mailbox capacity must be positive')

        self._capacity = capacity
        self._connections: dict[RelayAddress, InMemoryRelayConnection] = {}
        self._delivery_tasks: set[asyncio.Task[None]] = set()

    def create_connection(
        self,
        identity: RelayIdentity,
        delivery_handler: RelayDeliveryHandler | None = None,
    ) -> InMemoryRelayConnection:
        if identity.address in self._connections:
            raise RelayAddressInUseError(f'Relay address is already registered: {identity.address}')

        connection = InMemoryRelayConnection(relay=self, identity=identity)
        connection.set_delivery_handler(delivery_handler)
        self._connections[identity.address] = connection

        return connection

    def _get_connection(self, address: RelayAddress) -> InMemoryRelayConnection:
        connection = self._connections.get(address)
        if connection is None:
            raise UnknownRelayRecipientError(f'Unknown Relay recipient: {address}')

        return connection

    def _start_delivery(self, delivery: Coroutine[Any, Any, None]) -> None:
        # The event loop keeps only a weak reference to a task.
        task = asyncio.get_running_loop().create_task(delivery)
        self._delivery_tasks.add(task)
        task.add_done_callback(self._delivery_tasks.discard)
