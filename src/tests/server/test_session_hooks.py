import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core import InMemoryConversationStore
from ovid_core.runtime import AgentEvent, ConversationId
from ovid_core.server import (
    AgentRegistration,
    AgentRunRequest,
    AgentRunResponse,
    AuthorizationResult,
    RequestContext,
    ServerConfig,
    ServerErrorResponse,
)
from ovid_core.server.active_runs import _ActiveRun
from ovid_core.server.errors import _DuplicateRequestError
from ovid_core.server.runtime import _AgentServerRuntime
from ovid_core.services import AgentServices
from ovid_core.sessions import BaseSessionHook, SessionContext, SessionShutdownReason
from tests.server.server_helpers import build_registration
from tests.support.agent_consumer import AgentDependencies
from tests.support.session_consumer import RecordingSessionHook


_CONTEXT = RequestContext(method='POST', path='/run', request_id='request')


async def _allow(context: RequestContext, agent_id: str) -> AuthorizationResult:
    del context, agent_id

    return AuthorizationResult(allowed=True, principal='user-1')


def _build_runtime(
    registration: AgentRegistration[AgentDependencies, str],
    store: InMemoryConversationStore,
) -> _AgentServerRuntime:
    return _AgentServerRuntime(agents=(registration,), authorize=_allow, config=ServerConfig(), store=store)


async def _run(runtime: _AgentServerRuntime, request: AgentRunRequest) -> None:
    async with runtime.stream('writer', request, _CONTEXT) as stream:
        async for _ in stream:
            pass


async def test_server_starts_each_conversation_once_and_shuts_each_down_on_close() -> None:
    events: list[str] = []
    services = AgentServices()
    first_hook = RecordingSessionHook('a', events)
    hooks = (first_hook, RecordingSessionHook('b', events, failing=frozenset({'start'})))
    registration = replace(await build_registration(), session_hooks=hooks, session_services=services)
    runtime = _build_runtime(registration, InMemoryConversationStore())
    first, second = ConversationId.new(), ConversationId.new()

    await _run(runtime, AgentRunRequest(prompt='Write.', conversation_id=first))
    await _run(runtime, AgentRunRequest(prompt='Write again.', conversation_id=first))
    await _run(runtime, AgentRunRequest(prompt='Write.', conversation_id=second))

    assert events == ['a:start:0', 'b:start:0', 'a:start:0', 'b:start:0']
    assert [(context.agent_id, context.conversation_id) for context in first_hook.contexts] == [
        ('writer', first),
        ('writer', second),
    ]
    assert all(context.services is services for context in first_hook.contexts)

    await runtime.close()
    await runtime.close()

    assert events[4:] == [
        'b:shutdown:server_close',
        'a:shutdown:server_close',
        'b:shutdown:server_close',
        'a:shutdown:server_close',
    ]


async def test_refused_duplicate_request_starts_no_session() -> None:
    events: list[str] = []
    store = InMemoryConversationStore()
    registration = await build_registration()
    request = AgentRunRequest(prompt='Write.', conversation_id=ConversationId.new(), client_request_id='key')
    await _run(_build_runtime(registration, store), request)
    hooked = _build_runtime(replace(registration, session_hooks=(RecordingSessionHook('a', events),)), store)

    with pytest.raises(_DuplicateRequestError):
        await _run(hooked, request)
    await hooked.close()

    assert events == []


async def test_close_shuts_sessions_down_after_the_active_runs_end() -> None:
    started = asyncio.Event()
    operations: list[_ActiveRun] = []
    finished: list[bool] = []

    async def stream_until_blocked(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        started.set()
        await asyncio.Event().wait()
        yield 'never'

    class ObservingHook(BaseSessionHook):
        async def handle_session_shutdown(self, context: SessionContext, reason: SessionShutdownReason) -> None:
            finished.append(operations[0].done.done())

    async def send(event: AgentEvent | AgentRunResponse | ServerErrorResponse) -> None:
        del event

    registration = await build_registration(
        model=FunctionModel(stream_function=stream_until_blocked, model_name='server')
    )
    runtime = _build_runtime(replace(registration, session_hooks=(ObservingHook(),)), InMemoryConversationStore())

    async def execute(operation: _ActiveRun) -> None:
        await runtime.send_run_events(
            'writer', AgentRunRequest(prompt='Wait.'), _CONTEXT, send=send, operation=operation
        )

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        operations.append(runtime.runs.start('writer', None, tasks, execute))
        await started.wait()
        await runtime.close()

    assert finished == [True]
