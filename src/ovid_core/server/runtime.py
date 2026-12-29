import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any

from ovid_core.agent_runtime import AgentStream, OvidAgent
from ovid_core.messages.models import AgentMessage
from ovid_core.persistence import ConversationStore, RunJournal
from ovid_core.runs.commits import _RunEndSink
from ovid_core.runs.coordinator import _stream_persisted
from ovid_core.runs.history import _open_history
from ovid_core.runtime.events import AgentEvent, RunCompletedEvent, RunDeferredEvent, RunFailedEvent
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.server.active_runs import _ActiveRun, _ActiveRuns, _ConnectionOwner
from ovid_core.server.contracts import AgentRegistration, AuthorizationCallback, AuthorizationResult, RequestContext
from ovid_core.server.conversation_tree import _ConversationTrees
from ovid_core.server.conversations import _build_response_from_result, _build_stopped_partial, _load_stored_resume
from ovid_core.server.errors import (
    _AuthorizationDeniedError,
    _build_server_error,
    _run_failed_event,
    _UnknownAgentError,
)
from ovid_core.server.models import AgentRunRequest, AgentRunResponse, ServerConfig, ServerErrorResponse
from ovid_core.server.registry import AgentRegistry, _get_agent_concurrency
from ovid_core.server.sessions import _ServerSessions


@dataclass(frozen=True, slots=True)
class _AgentServerSession:
    agent: OvidAgent[Any, Any]
    deps: Any
    messages: tuple[AgentMessage, ...]
    conversation_id: ConversationId
    deadline: asyncio.Timeout
    journal: RunJournal | None


class _AgentServerRuntime:
    def __init__(
        self,
        *,
        agents: Sequence[AgentRegistration[Any, Any]],
        authorize: AuthorizationCallback,
        config: ServerConfig,
        store: ConversationStore | None,
    ) -> None:
        self.agents = agents if isinstance(agents, AgentRegistry) else AgentRegistry(agents)
        self._authorize = authorize
        self._config = config
        self._store = store
        self._active_runs = _ActiveRuns()
        self._global_limit = asyncio.Semaphore(config.max_concurrency)
        self._agent_limits: dict[str, asyncio.Semaphore] = {}
        self._sessions = _ServerSessions(timeout_seconds=config.session_hook_timeout_seconds)
        self.trees = _ConversationTrees(
            store=store, runs=self._active_runs, sessions=self._sessions, authorized=self.check_authorization
        )

    @property
    def runs(self) -> _ActiveRuns:
        return self._active_runs

    async def send_run_events(
        self,
        agent_id: str,
        request: AgentRunRequest,
        context: RequestContext,
        *,
        send: Callable[[AgentEvent | AgentRunResponse | ServerErrorResponse], Awaitable[None]],
        operation: _ActiveRun,
    ) -> None:
        last_event: AgentEvent | None = None
        completion: RunCompletedEvent | RunDeferredEvent | None = None
        try:
            async with self.stream(agent_id, request, context, operation=operation) as stream:
                async for event in stream:
                    if isinstance(event, RunCompletedEvent | RunDeferredEvent):
                        completion = event
                        continue
                    last_event = event
                    if not isinstance(event, RunFailedEvent):
                        await send(event)

                result = _build_response_from_result(stream.result, self.get_agent(agent_id).redactor)

        except asyncio.CancelledError as error:
            if not operation.cancelled:
                raise
            await self._send_failure(error, last_event=last_event, operation=operation, send=send)
            return
        except Exception as error:
            await self._send_failure(error, last_event=last_event, operation=operation, send=send)
            return
        if completion is not None:
            await send(completion)
        await send(result)

    async def _send_failure(
        self,
        error: BaseException,
        *,
        last_event: AgentEvent | None,
        operation: _ActiveRun,
        send: Callable[[AgentEvent | AgentRunResponse | ServerErrorResponse], Awaitable[None]],
    ) -> None:
        operation.terminal = True
        failure = _build_server_error(error)
        if isinstance(last_event, RunFailedEvent):
            await send(last_event.model_copy(update={'persisted': operation.persisted}))
        elif last_event is not None:
            await send(_run_failed_event(error, failure, after=last_event, persisted=operation.persisted))
        await send(failure)

    @asynccontextmanager
    async def stream(
        self,
        agent_id: str,
        request: AgentRunRequest,
        context: RequestContext,
        *,
        operation: _ActiveRun | None = None,
    ) -> AsyncGenerator[AgentStream[Any]]:
        lifetime = self._active_runs.run(agent_id) if operation is None else nullcontext(operation)
        async with lifetime as active:
            async with self.open_session(
                agent_id,
                request.conversation_id,
                context,
                operation=active,
                resume=request.resume,
                client_request_id=request.client_request_id,
            ) as session:
                continued = request.continue_pending
                run = session.agent.stream(
                    self._active_runs.get_continued_prompt(session.conversation_id) if continued else request.prompt,
                    resume=await _load_stored_resume(self._store, session.conversation_id, session.messages, request),
                    deps=session.deps,
                    messages=session.messages,
                    conversation_id=session.conversation_id,
                    run_id=active.run_id,
                    journal=session.journal,
                    pending=None
                    if continued
                    else self._active_runs.get_pending_content(active, session.conversation_id),
                )
                async with _stream_persisted(
                    self._store,
                    run,
                    journal=session.journal,
                    shutdown_grace_seconds=self._config.shutdown_grace_seconds,
                    stopped=lambda partial, error: _build_stopped_partial(partial, error, session.deadline),
                    ended=self.build_run_end_sink(agent_id),
                    record=active,
                ) as stream:
                    active.stream = stream
                    yield stream
                active.terminal = True

    @asynccontextmanager
    async def open_session(
        self,
        agent_id: str,
        conversation_id: ConversationId | None,
        context: RequestContext,
        *,
        operation: _ActiveRun | None = None,
        resume: bool = False,
        client_request_id: str | None = None,
    ) -> AsyncGenerator[_AgentServerSession]:
        registration = self._get_registration(agent_id)
        if agent_id not in self._agent_limits:
            self._agent_limits[agent_id] = asyncio.Semaphore(
                _get_agent_concurrency(registration, self._config.max_concurrency)
            )

        async with self._global_limit, self._agent_limits[agent_id]:
            async with asyncio.timeout(self._get_run_timeout(registration)) as deadline:
                conversation_id = conversation_id or ConversationId.new()
                context = context.with_conversation(conversation_id)
                _, authorization = await self.check_authorization(agent_id, context)
                if operation is not None:
                    operation.authorization = authorization
                    self._active_runs.admit(operation, conversation_id)
                opened = await _open_history(
                    self._store,
                    conversation_id,
                    admitted=operation is not None,
                    resume_limit=self._config.resume_restart_limit if resume else None,
                    client_request_id=client_request_id,
                )
                await self._sessions.start(registration, conversation_id, opened.messages, lost_runs=opened.lost_runs)

                yield _AgentServerSession(
                    agent=registration.agent,
                    deps=await registration.build_dependencies(context, authorization),
                    messages=opened.messages,
                    conversation_id=conversation_id,
                    deadline=deadline,
                    journal=opened.journal,
                )

    def build_run_end_sink(self, agent_id: str) -> _RunEndSink | None:
        registration = self._get_registration(agent_id)

        return partial(self._sessions.handle_run_end, registration) if registration.session_hooks else None

    async def check_authorization(
        self, agent_id: str, context: RequestContext
    ) -> tuple[AgentRegistration[Any, Any], AuthorizationResult]:
        registration = self._get_registration(agent_id)
        async with asyncio.timeout(self._config.request_timeout_seconds):
            authorization = await self._authorize(context, registration.id)
        if not authorization.allowed:
            raise _AuthorizationDeniedError
        return registration, authorization

    async def resolve_principal(self, agent_id: str, context: RequestContext) -> str:
        _, authorization = await self.check_authorization(agent_id, context)
        if authorization.principal is None:
            raise _AuthorizationDeniedError
        return authorization.principal

    async def cancel_owned(self, run_id: RunId, owner: _ConnectionOwner) -> None:
        await self._active_runs.cancel_owned(run_id, owner)

    async def disconnect(self, operation: _ActiveRun) -> None:
        await self._active_runs.disconnect(operation)

    async def close(self) -> None:
        await self._active_runs.close()
        await self._sessions.close()

    def get_agent(self, agent_id: str) -> OvidAgent[Any, Any]:
        return self._get_registration(agent_id).agent

    def _get_registration(self, agent_id: str) -> AgentRegistration[Any, Any]:
        registration = self.agents.get(agent_id)
        if registration is None:
            raise _UnknownAgentError

        return registration

    def _get_run_timeout(self, registration: AgentRegistration[Any, Any]) -> float | None:
        timeouts = (registration.agent.diagnostics.policy.timeout_seconds, self._config.run_timeout_seconds)

        return min((timeout for timeout in timeouts if timeout is not None), default=None)
