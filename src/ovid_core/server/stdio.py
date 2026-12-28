import asyncio
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import Any

from ovid_core.persistence import ConversationStore, ConversationTreeStore
from ovid_core.reports import ReportSource
from ovid_core.runtime.events import CapabilityEvent
from ovid_core.server.contracts import AgentRegistration, AuthorizationCallback, CommandRegistration, LifecycleCallback
from ovid_core.server.conversation_tree import _TREE_COMMANDS
from ovid_core.server.event_hub import ApplicationEvent, ServerEventHub
from ovid_core.server.lifespan import _run_server_lifespan
from ovid_core.server.models import ServerConfig
from ovid_core.server.registry import AgentRegistry
from ovid_core.server.runtime import _AgentServerRuntime
from ovid_core.server.stdio_connection import _StdioConnection, _StdioWrite


type _StdioRead = Callable[[int], Awaitable[bytes]]

# `ovid_core.testing` sets this in the task of a server that runs in the process of its test.
_STREAMS: ContextVar[tuple[_StdioRead, _StdioWrite] | None] = ContextVar('_STREAMS', default=None)


class StdioAgentServer:
    def __init__(
        self,
        *,
        agents: Sequence[AgentRegistration[Any, Any]],
        commands: Sequence[CommandRegistration],
        authorize: AuthorizationCallback,
        config: ServerConfig,
        store: ConversationStore | None,
        startup: LifecycleCallback | None,
        shutdown: LifecycleCallback | None,
        disconnected: Callable[[], None] | None,
        report_sources: Sequence[ReportSource],
        events: ServerEventHub | None = None,
    ) -> None:
        self._agents = agents if isinstance(agents, AgentRegistry) else tuple(agents)
        self._builtins = _TREE_COMMANDS if isinstance(store, ConversationTreeStore) else {}
        self._commands = _build_command_map(commands, self._builtins)
        self._authorize = authorize
        self._config = config
        self._runtime = _AgentServerRuntime(agents=agents, authorize=authorize, config=config, store=store)
        self._startup = startup
        self._shutdown = shutdown
        self._disconnected = disconnected
        self._events = events
        for source in report_sources:
            source.bind_report(self._runtime.runs.follow_up_conversation)

    async def run(self) -> None:
        reader, writer = _STREAMS.get() or (_read_stdin, _write_stdout)
        await self._serve(reader=reader, writer=writer)

    async def _serve(self, *, reader: _StdioRead, writer: _StdioWrite) -> None:
        async with (
            _run_server_lifespan(
                startup=self._startup,
                shutdown=self._shutdown,
                shutdown_grace_seconds=self._config.shutdown_grace_seconds,
            ),
            asyncio.TaskGroup() as tasks,
        ):
            connection = _StdioConnection(
                agents=self._agents,
                commands=self._commands,
                builtins=self._builtins,
                authorize=self._authorize,
                config=self._config,
                runtime=self._runtime,
                writer=writer,
                tasks=tasks,
            )
            forwarding = None
            if self._events is not None:
                forwarding = tasks.create_task(_write_events(connection, self._events.subscribe()))
            try:
                while line := await reader(self._config.max_body_bytes + 1):
                    if len(line) > self._config.max_body_bytes:
                        await connection.write_error(None, 'request_too_large', 'Request exceeds limit')
                        return
                    await connection.receive(line)
            finally:
                if self._disconnected is not None:
                    self._disconnected()
                if forwarding is not None:
                    forwarding.cancel()
                async with asyncio.timeout(self._config.shutdown_grace_seconds):
                    await self._runtime.close()


def create_stdio_server(
    *,
    agents: Sequence[AgentRegistration[Any, Any]],
    authorize: AuthorizationCallback,
    commands: Sequence[CommandRegistration] = (),
    config: ServerConfig = ServerConfig(),
    store: ConversationStore | None = None,
    startup: LifecycleCallback | None = None,
    shutdown: LifecycleCallback | None = None,
    disconnected: Callable[[], None] | None = None,
    report_sources: Sequence[ReportSource] = (),
    events: ServerEventHub | None = None,
) -> StdioAgentServer:
    """Create the server. It calls `disconnected` when the client is gone, before it waits for the active work."""
    return StdioAgentServer(
        agents=agents,
        commands=commands,
        authorize=authorize,
        config=config,
        store=store,
        startup=startup,
        shutdown=shutdown,
        disconnected=disconnected,
        report_sources=report_sources,
        events=events,
    )


def _build_command_map(
    commands: Sequence[CommandRegistration], builtins: Mapping[str, str]
) -> dict[str, CommandRegistration]:
    mapped = {command.id: command for command in commands}

    if len(mapped) != len(commands) or mapped.keys() & builtins.keys():
        raise ValueError('command registration ids must be unique and must not use a built-in command id')

    return mapped


async def _write_events(
    connection: _StdioConnection, events: AsyncIterator[CapabilityEvent | ApplicationEvent]
) -> None:
    async for event in events:
        await connection.write_frame(None, event)


async def _read_stdin(limit: int) -> bytes:
    return await asyncio.to_thread(sys.stdin.buffer.readline, limit)


async def _write_stdout(payload: bytes) -> None:
    await asyncio.to_thread(_write_stdout_sync, payload)


def _write_stdout_sync(payload: bytes) -> None:
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()
