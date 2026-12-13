import json
import math
import time
from collections.abc import AsyncGenerator, AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx2

from ovid_core.adapters.pydantic_ai._subscription import json_error_response, read_error_response, scrubbed
from ovid_core.claude.auth import ClaudeAuth
from ovid_core.claude.identity import ClaudeCodeIdentity, strip_tool_prefix
from ovid_core.claude.models import ClaudeTokens
from ovid_core.models import BaseModel


SESSION_HEADER = 'x-claude-code-session-id'
_MESSAGES_PATH = '/v1/messages'
_LIMIT_RESET = 'anthropic-ratelimit-unified-reset'
_ENCODING_HEADERS = frozenset({'content-encoding', 'content-length', 'transfer-encoding'})
_LIMIT_WINDOW = 'anthropic-ratelimit-unified-representative-claim'


class _ClaudeErrorDetails(BaseModel):
    error_code: str


class _ClaudeErrorDetail(BaseModel):
    type: str
    message: str
    details: _ClaudeErrorDetails | None = None


class _ClaudeErrorBody(BaseModel):
    type: str = 'error'
    error: _ClaudeErrorDetail


class _ClaudeHttpxAuth(httpx2.Auth):
    def __init__(self, auth: ClaudeAuth, identity: ClaudeCodeIdentity) -> None:
        self._auth = auth
        self._identity = identity

    async def async_auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        tokens = await self._auth._request_tokens()
        version = self._identity.version
        response = yield self._prepared(request, tokens)
        if response.status_code == 401:
            await response.aread()
            tokens = await self._auth._request_tokens(force_refresh=True)
            response = yield self._prepared(request, tokens)
        if response.status_code < 400:
            return

        error_text = (await response.aread()).decode(errors='replace')
        if self._identity.adopt_required_version(error_text, sent_version=version):
            yield self._prepared(request, tokens)

    def _prepared(self, request: httpx2.Request, tokens: ClaudeTokens) -> httpx2.Request:
        session_id = request.headers.get(SESSION_HEADER) or self._identity.session_id
        headers = httpx2.Headers(
            {
                key: value
                for key, value in request.headers.items()
                if key not in {'x-api-key', 'content-length'} and not key.startswith('x-stainless-')
            }
        )
        headers.update(self._identity.headers(session_id=session_id, betas=request.headers.get('anthropic-beta')))
        headers['authorization'] = f'Bearer {tokens.access_token.get_secret_value()}'
        content = request.content
        if request.method == 'POST' and request.url.path == _MESSAGES_PATH:
            content = self._identity.body(content, session_id=session_id, account_id=tokens.account_id)

        return httpx2.Request(
            request.method,
            request.url,
            headers=headers,
            content=content,
            extensions=request.extensions,
        )


class _ClaudeTransport(httpx2.AsyncBaseTransport):
    def __init__(self, wrapped: httpx2.AsyncBaseTransport) -> None:
        self._wrapped = wrapped

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        try:
            response = await self._wrapped.handle_async_request(request)
        except httpx2.RequestError as error:
            raise type(error)('Claude API request failed', request=request) from None
        if response.status_code >= 400:
            return await _redacted(response, request=request)
        if request.url.path != _MESSAGES_PATH:
            return response

        headers = [(key, value) for key, value in response.headers.items() if key not in _ENCODING_HEADERS]
        if response.headers.get('content-type', '').startswith('text/event-stream'):
            stream = _LocalToolNameStream(response)
            return httpx2.Response(response.status_code, headers=headers, stream=stream, request=request)

        message = json.loads(await response.aread())
        for block in message.get('content', []):
            _strip_tool_use(block)
        return httpx2.Response(response.status_code, headers=headers, json=message, request=request)

    async def aclose(self) -> None:
        await self._wrapped.aclose()


class _LocalToolNameStream(httpx2.AsyncByteStream):
    def __init__(self, response: httpx2.Response) -> None:
        self._response = response

    async def __aiter__(self) -> AsyncIterator[bytes]:
        pending = b''
        async for chunk in self._response.aiter_bytes():
            *lines, pending = (pending + chunk).split(b'\n')
            for line in lines:
                yield _local_event_line(line) + b'\n'
        yield _local_event_line(pending)

    async def aclose(self) -> None:
        await self._response.aclose()


def _local_event_line(line: bytes) -> bytes:
    if not line.startswith(b'data:') or b'"tool_use"' not in line:
        return line

    event = json.loads(line.removeprefix(b'data:'))
    _strip_tool_use(event.get('content_block', {}))
    return f'data: {json.dumps(event, ensure_ascii=False)}'.encode()


def _strip_tool_use(block: dict[str, Any]) -> None:
    if block.get('type') == 'tool_use':
        block['name'] = strip_tool_prefix(block['name'])


async def _redacted(response: httpx2.Response, *, request: httpx2.Request) -> httpx2.Response:
    content, headers = await read_error_response(response)
    body = _sanitized_body(content, status_code=response.status_code)
    reset = headers.get(_LIMIT_RESET, '')
    if response.status_code == 429 and reset.isdigit():
        body = _subscription_limit(window=headers.get(_LIMIT_WINDOW, 'unknown'), reset=int(reset))
        headers.pop('retry-after-ms', None)
        headers['retry-after'] = str(max(0, math.ceil(int(reset) - time.time())))

    return json_error_response(body, status_code=response.status_code, headers=headers, request=request)


def _sanitized_body(content: bytes, *, status_code: int) -> _ClaudeErrorBody:
    try:
        payload = json.loads(content)
    except ValueError:
        payload = None
    match payload:
        case {'error': {'type': str() as error_type, 'message': str() as message}}:
            code = error_code(payload)
            return _ClaudeErrorBody(
                error=_ClaudeErrorDetail(
                    type=scrubbed(error_type),
                    message=scrubbed(message),
                    details=None if code is None else _ClaudeErrorDetails(error_code=scrubbed(code)),
                )
            )
    return _ClaudeErrorBody(
        error=_ClaudeErrorDetail(type='api_error', message=f'Claude API returned a {status_code // 100}xx status')
    )


def error_code(body: object | None) -> str | None:
    match body:
        case {'error': {'details': {'error_code': str() as code}}}:
            return code
    return None


def _subscription_limit(*, window: str, reset: int) -> _ClaudeErrorBody:
    reset_at = datetime.fromtimestamp(reset, UTC)
    message = (
        f'The Claude subscription limit of the {window} window is reached. '
        f'The limit resets at {reset_at:%Y-%m-%d %H:%M} UTC.'
    )

    return _ClaudeErrorBody(
        error=_ClaudeErrorDetail(
            type='rate_limit_error',
            message=message,
            details=_ClaudeErrorDetails(error_code='subscription_limit'),
        )
    )
