import json
from collections.abc import AsyncGenerator

import httpx2

from ovid_core.adapters.pydantic_ai._subscription import build_json_error_response, read_error_response, scrub_text
from ovid_core.codex.auth import CodexAuth
from ovid_core.codex.models import CodexTokens
from ovid_core.codex.tokens import get_codex_account_id
from ovid_core.models import BaseModel


class _CodexErrorDetail(BaseModel):
    code: str | None = None
    type: str | None = None
    message: str


class _CodexErrorBody(BaseModel):
    error: _CodexErrorDetail


class _RedactingTransport(httpx2.AsyncBaseTransport):
    def __init__(self, wrapped: httpx2.AsyncBaseTransport) -> None:
        self._wrapped = wrapped

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        try:
            response = await self._wrapped.handle_async_request(request)
        except httpx2.RequestError as error:
            raise type(error)('Codex backend request failed', request=request) from None
        if response.status_code < 400:
            return response

        content, headers = await read_error_response(response)
        body = _sanitize_body(content, status_code=response.status_code)

        return build_json_error_response(body, status_code=response.status_code, headers=headers, request=request)

    async def aclose(self) -> None:
        await self._wrapped.aclose()


def _sanitize_body(content: bytes, *, status_code: int) -> _CodexErrorBody:
    try:
        payload = json.loads(content)
    except ValueError:
        payload = None
    error = payload.get('error') if isinstance(payload, dict) else None
    if isinstance(error, str):
        error = {'message': error}
    fallback = f'Codex backend returned a {status_code // 100}xx status'
    if not isinstance(error, dict):
        return _CodexErrorBody(error=_CodexErrorDetail(message=fallback))

    code, error_type, message = (error.get(key) for key in ('code', 'type', 'message'))

    return _CodexErrorBody(
        error=_CodexErrorDetail(
            code=scrub_text(code) if isinstance(code, str) else None,
            type=scrub_text(error_type) if isinstance(error_type, str) else None,
            message=scrub_text(message) if isinstance(message, str) else fallback,
        )
    )


class _CodexHttpxAuth(httpx2.Auth):
    def __init__(self, auth: CodexAuth) -> None:
        self._auth = auth

    async def async_auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        tokens = await self._auth._request_tokens()
        response = yield _prepare_request(request, tokens)
        if response.status_code == 401:
            await response.aread()
            tokens = await self._auth._request_tokens(force_refresh=True)
            response = yield _prepare_request(request, tokens)
            if response.status_code == 401:
                self._auth._mark_rejected(tokens)


def _prepare_request(request: httpx2.Request, tokens: CodexTokens) -> httpx2.Request:
    request.headers.pop('x-api-key', None)
    request.headers['authorization'] = f'Bearer {tokens.access_token.get_secret_value()}'
    request.headers['chatgpt-account-id'] = get_codex_account_id(tokens)
    request.headers['openai-beta'] = 'responses=experimental'
    request.headers['originator'] = 'ovid_core'
    return request
