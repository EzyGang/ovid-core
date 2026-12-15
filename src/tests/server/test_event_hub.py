import asyncio
import json
from typing import Any

from ovid_core.server import (
    ApplicationEvent,
    AuthorizationResult,
    RequestContext,
    ServerEventHub,
    StdioInitializeRequest,
    create_stdio_server,
)


async def _authorize(_: RequestContext, __: str) -> AuthorizationResult:
    return AuthorizationResult(allowed=True)


async def test_stdio_writes_an_application_event_with_no_request_id_while_no_run_is_active() -> None:
    hub = ServerEventHub()
    server = create_stdio_server(agents=(), authorize=_authorize, events=hub)
    lines: asyncio.Queue[bytes] = asyncio.Queue()
    frames: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

    async def write(payload: bytes) -> None:
        frames.put_nowait(json.loads(payload))

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(server._serve(reader=lambda _: lines.get(), writer=write))
        # The server subscribes before it reads the first request, so this reply shows an open subscription.
        lines.put_nowait(f'{StdioInitializeRequest(request_id="init").model_dump_json()}\n'.encode())
        initialized = await frames.get()
        hub.publish(ApplicationEvent(event='app.status', payload={'text': 'ready'}))
        frame = await frames.get()
        lines.put_nowait(b'')

    assert initialized['type'] == 'initialized'
    assert frame == {
        'version': 1,
        'request_id': None,
        'type': 'event',
        'event': {'kind': 'application_event', 'event': 'app.status', 'payload': {'text': 'ready'}},
    }


async def test_publish_with_no_subscriber_drops_the_event_and_close_ends_each_subscription() -> None:
    hub = ServerEventHub()
    dropped, kept = ApplicationEvent(event='app.dropped'), ApplicationEvent(event='app.kept')

    hub.publish(dropped)
    first, second = hub.subscribe(), hub.subscribe()
    hub.publish(kept)
    hub.close()
    hub.publish(dropped)

    async with asyncio.timeout(5):
        assert [event async for event in first] == [kept]
        assert [event async for event in second] == [kept]
