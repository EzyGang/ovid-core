import asyncio

from ovid_core.server import (
    ApplicationEvent,
    ServerEventHub,
    StdioEventResponse,
    allow_parent_process,
    create_stdio_server,
)
from ovid_core.testing import open_stdio_client


async def test_stdio_writes_an_application_event_with_no_request_id_while_no_run_is_active() -> None:
    hub = ServerEventHub()
    server = create_stdio_server(agents=(), authorize=allow_parent_process, events=hub)
    status = ApplicationEvent(event='app.status', payload={'text': 'ready'})

    async with open_stdio_client(server.run, timeout_seconds=5) as client:
        # The server subscribes before it reads the first request, so this reply shows an open subscription.
        await client.initialize()
        hub.publish(status)
        await client.wait_for_event('app.status')

    assert client.responses[1:] == [StdioEventResponse(request_id=None, event=status)]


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
