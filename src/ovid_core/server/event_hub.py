import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Literal

from pydantic import Field, JsonValue

from ovid_core.models import BaseModel
from ovid_core.runtime.events import CapabilityEvent


class ApplicationEvent(BaseModel):
    kind: Literal['application_event'] = 'application_event'
    event: str = Field(min_length=1)
    payload: JsonValue = None


class ServerEventHub:
    """The hub keeps no event, so an event with no subscriber is lost and a subscription gets no earlier event."""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[CapabilityEvent | ApplicationEvent]] = set()

    def publish(self, event: CapabilityEvent | ApplicationEvent) -> None:
        for queue in self._subscribers:
            queue.put_nowait(event)

    def subscribe(self) -> AsyncIterator[CapabilityEvent | ApplicationEvent]:
        queue: asyncio.Queue[CapabilityEvent | ApplicationEvent] = asyncio.Queue()
        self._subscribers.add(queue)

        return self._stream_events(queue)

    async def _stream_events(
        self, queue: asyncio.Queue[CapabilityEvent | ApplicationEvent]
    ) -> AsyncIterator[CapabilityEvent | ApplicationEvent]:
        try:
            with suppress(asyncio.QueueShutDown):
                while True:
                    yield await queue.get()
        finally:
            self._subscribers.discard(queue)

    def close(self) -> None:
        for queue in self._subscribers:
            queue.shutdown()
        self._subscribers.clear()
