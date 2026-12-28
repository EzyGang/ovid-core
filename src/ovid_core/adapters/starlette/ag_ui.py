import asyncio
from collections.abc import AsyncIterator, Sequence
from functools import partial
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from ovid_core.adapters.pydantic_ai.ag_ui import AGUIAuthorityError, AGUINativeEvent, PydanticAIAGUIRun
from ovid_core.adapters.starlette.http import (
    ClientAuthorityError,
    _apply_cors,
    _build_error_response,
    build_request_context,
    read_json_body,
)
from ovid_core.persistence import ConversationStore
from ovid_core.runs.commits import _persist_result, _persist_stopped_run
from ovid_core.server.contracts import AgentRegistration, AuthorizationCallback, RequestContext
from ovid_core.server.conversations import _build_stopped_partial
from ovid_core.server.models import ServerConfig
from ovid_core.server.runtime import _AgentServerRuntime


def create_starlette_ag_ui_app(
    *,
    agents: Sequence[AgentRegistration[Any, Any]],
    authorize: AuthorizationCallback,
    config: ServerConfig,
    store: ConversationStore | None,
) -> Starlette:
    runtime = _AgentServerRuntime(agents=agents, authorize=authorize, config=config, store=store)
    app = Starlette(
        routes=[
            Route(
                '/agents/{agent_id:str}',
                partial(_run, runtime=runtime, config=config, store=store),
                methods=['POST'],
            )
        ]
    )
    _apply_cors(app, config.allowed_origins)

    return app


async def _run(
    request: Request,
    *,
    runtime: _AgentServerRuntime,
    config: ServerConfig,
    store: ConversationStore | None,
) -> Response:
    agent_id = request.path_params['agent_id']

    try:
        body = await read_json_body(
            request,
            max_body_bytes=config.max_body_bytes,
            timeout_seconds=config.request_timeout_seconds,
        )
        integration = PydanticAIAGUIRun(
            agent=runtime.get_agent(agent_id),
            agent_id=agent_id,
            body=body,
            accept=request.headers.get('accept'),
        )
    except AGUIAuthorityError:
        return _build_error_response(ClientAuthorityError())
    except Exception as error:
        return _build_error_response(error)

    native_events = _stream_native_events(
        runtime=runtime,
        integration=integration,
        agent_id=agent_id,
        context=build_request_context(request),
        store=store,
        config=config,
    )

    complete = partial(_persist_result, store, journal=None, ended=runtime.build_run_end_sink(agent_id))
    return integration.build_streaming_response(integration.stream(native_events, on_complete=complete))


async def _stream_native_events[Deps, Output](
    *,
    runtime: _AgentServerRuntime,
    integration: PydanticAIAGUIRun[Deps, Output],
    agent_id: str,
    context: RequestContext,
    store: ConversationStore | None,
    config: ServerConfig,
) -> AsyncIterator[AGUINativeEvent]:
    async with runtime.open_session(agent_id, integration.conversation_id, context) as session:
        try:
            async for event in integration.stream_native_events(
                deps=session.deps,
                messages=session.messages,
                conversation_id=session.conversation_id,
            ):
                yield event
        except (Exception, asyncio.CancelledError) as error:
            await _persist_stopped_run(
                store,
                _build_stopped_partial(integration.get_partial(), error, session.deadline),
                journal=None,
                ended=runtime.build_run_end_sink(agent_id),
                grace_seconds=config.shutdown_grace_seconds,
            )
            raise
