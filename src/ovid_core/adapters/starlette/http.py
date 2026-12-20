import asyncio
from collections.abc import Sequence
from http import HTTPStatus
from uuid import uuid4

from pydantic import BaseModel as PydanticModel
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import Response

from ovid_core.server.contracts import RequestContext
from ovid_core.server.errors import _build_server_error
from ovid_core.server.models import ServerConfig, ServerErrorResponse


_SERVER_ERROR_STATUS = {
    'agent_not_found': HTTPStatus.NOT_FOUND,
    'forbidden': HTTPStatus.FORBIDDEN,
    'conversation_busy': HTTPStatus.CONFLICT,
    'entry_not_found': HTTPStatus.NOT_FOUND,
    'fork_cancelled': HTTPStatus.CONFLICT,
    'conversation_tree_unsupported': HTTPStatus.NOT_IMPLEMENTED,
    'timeout': HTTPStatus.GATEWAY_TIMEOUT,
    'agent_run_failed': HTTPStatus.BAD_GATEWAY,
    'provider_error': HTTPStatus.BAD_GATEWAY,
    'run_not_active': HTTPStatus.NOT_FOUND,
    'steer_queue_full': HTTPStatus.TOO_MANY_REQUESTS,
}


class BodyTooLargeError(Exception):
    pass


class ClientAuthorityError(Exception):
    pass


class InvalidRequestError(Exception):
    pass


class UnsupportedMediaTypeError(Exception):
    pass


async def read_json_body(request: Request, *, max_body_bytes: int, timeout_seconds: float | None) -> bytes:
    async with asyncio.timeout(timeout_seconds):
        return await _read_json_body(request, max_body_bytes)


async def _read_json_body(request: Request, max_body_bytes: int) -> bytes:
    if request.headers.get('content-type', '').partition(';')[0].strip().casefold() != 'application/json':
        raise UnsupportedMediaTypeError

    content_length = request.headers.get('content-length')
    if content_length is not None and _parse_content_length(content_length) > max_body_bytes:
        raise BodyTooLargeError

    chunks: list[bytes] = []
    size = 0

    async for chunk in request.stream():
        size += len(chunk)
        if size > max_body_bytes:
            raise BodyTooLargeError

        chunks.append(chunk)

    return b''.join(chunks)


def _apply_cors(app: Starlette, allowed_origins: Sequence[str]) -> None:
    if not allowed_origins:
        return

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=('GET', 'POST', 'DELETE'),
        allow_headers=('Authorization', 'Content-Type', 'Traceparent'),
    )


def build_request_context(request: Request) -> RequestContext:
    return RequestContext(
        method=request.method,
        path=request.url.path,
        headers=request.headers.items(),
        client_host=request.client.host if request.client is not None else None,
        request_id=str(uuid4()),
    )


def _parse_content_length(value: str) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise InvalidRequestError from error


def _build_error_response(error: Exception) -> Response:
    payload, status = _build_error_payload(error)

    return Response(
        content=payload.model_dump_json(),
        status_code=status,
        media_type='application/json',
    )


def _build_error_payload(error: Exception) -> tuple[ServerErrorResponse, HTTPStatus]:
    if isinstance(error, BodyTooLargeError):
        return ServerErrorResponse(
            code='body_too_large',
            message='Request body exceeds the configured limit',
        ), HTTPStatus.REQUEST_ENTITY_TOO_LARGE

    if isinstance(error, UnsupportedMediaTypeError):
        return ServerErrorResponse(
            code='unsupported_media_type',
            message='Content-Type must be application/json',
        ), HTTPStatus.UNSUPPORTED_MEDIA_TYPE

    if isinstance(error, (ValidationError, InvalidRequestError)):
        return ServerErrorResponse(
            code='invalid_request',
            message='Request body is invalid',
        ), HTTPStatus.UNPROCESSABLE_ENTITY

    if isinstance(error, ClientAuthorityError):
        return ServerErrorResponse(
            code='client_authority_denied',
            message='Client-controlled run state is not accepted',
        ), HTTPStatus.UNPROCESSABLE_ENTITY

    payload = _build_server_error(error)
    status = _SERVER_ERROR_STATUS.get(payload.code, HTTPStatus.INTERNAL_SERVER_ERROR)

    return payload, status


async def _read_request_payload[Payload: PydanticModel](
    request: Request,
    config: ServerConfig,
    model: type[Payload],
) -> Payload:
    body = await read_json_body(
        request,
        max_body_bytes=config.max_body_bytes,
        timeout_seconds=config.request_timeout_seconds,
    )

    return model.model_validate_json(body)


def _build_model_response(payload: PydanticModel, *, status: HTTPStatus = HTTPStatus.OK) -> Response:
    return Response(content=payload.model_dump_json(), status_code=status, media_type='application/json')
