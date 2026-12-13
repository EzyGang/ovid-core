from functools import partial

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from ovid_core.adapters.starlette.http import (
    _build_error_response,
    _build_model_response,
    _read_request_payload,
    build_request_context,
)
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.models import ConversationEntryRequest, ServerConfig
from ovid_core.server.runtime import _AgentServerRuntime


def _build_tree_routes(runtime: _AgentServerRuntime, config: ServerConfig) -> tuple[Route, ...]:
    path = '/agents/{agent_id:str}/conversations/{conversation_id:str}'

    return (
        Route(f'{path}/tree', partial(_handle_tree, runtime=runtime), methods=['GET']),
        Route(f'{path}/branch', partial(_move, runtime=runtime, config=config, mode='branch'), methods=['POST']),
        Route(f'{path}/fork', partial(_move, runtime=runtime, config=config, mode='fork'), methods=['POST']),
    )


async def _handle_tree(request: Request, *, runtime: _AgentServerRuntime) -> Response:
    try:
        conversation_id = ConversationId.model_validate(request.path_params['conversation_id'])
        response = await runtime.trees.get_tree(
            request.path_params['agent_id'], conversation_id, build_request_context(request)
        )
    except Exception as error:
        return _build_error_response(error)
    return _build_model_response(response)


async def _move(request: Request, *, runtime: _AgentServerRuntime, config: ServerConfig, mode: str) -> Response:
    try:
        conversation_id = ConversationId.model_validate(request.path_params['conversation_id'])
        payload = await _read_request_payload(request, config, ConversationEntryRequest)
        operation = runtime.trees.branch if mode == 'branch' else runtime.trees.fork
        response = await operation(
            request.path_params['agent_id'], conversation_id, payload.entry_id, build_request_context(request)
        )
    except Exception as error:
        return _build_error_response(error)
    return _build_model_response(response)
