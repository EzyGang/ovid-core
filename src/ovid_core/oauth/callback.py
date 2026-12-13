from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast
from urllib.parse import parse_qs, urlsplit

from ovid_core.errors import AuthenticationError
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.pkce import PkceSecrets


type AuthorizationUrlBuilder = Callable[[str, PkceSecrets], str]


@dataclass(frozen=True, slots=True)
class CodeSubmission:
    code: str
    response: asyncio.Future[tuple[int, str]]

    def finish(self, *, success: bool) -> None:

        status = 200 if success else 500
        message = (
            'Login complete. You can close this window.' if success else 'Login failed. Return to the application.'
        )
        self.response.set_result((status, message))


class CodeSubmissions:
    """Deliver authorization codes to a waiting login and report the result to each sender."""

    def __init__(self, *, errors: OAuthErrors) -> None:
        self._errors = errors
        self._submissions: asyncio.Queue[CodeSubmission | AuthenticationError] = asyncio.Queue()
        self._pending: set[asyncio.Future[tuple[int, str]]] = set()

    async def wait_for_submission(self) -> CodeSubmission:
        result = await self._submissions.get()

        if isinstance(result, AuthenticationError):
            raise result

        return result

    def fail(self, error: AuthenticationError) -> None:
        self._submissions.put_nowait(error)

    async def submit(self, code: str) -> tuple[int, str]:
        response = asyncio.get_running_loop().create_future()
        self._pending.add(response)
        self._submissions.put_nowait(CodeSubmission(code=code, response=response))
        try:
            return await response
        finally:
            self._pending.discard(response)

    async def close(self) -> None:
        for response in self._pending:
            if not response.done():
                response.set_result((503, 'Login cancelled. Return to the application.'))
        self.fail(self._errors('login was cancelled'))


class LoopbackCallbackServer(CodeSubmissions):
    def __init__(
        self,
        *,
        server: asyncio.Server,
        errors: OAuthErrors,
        pkce: PkceSecrets,
        redirect_uri: str,
        authorization_url: str,
        reject_state_mismatch: bool,
    ) -> None:
        super().__init__(errors=errors)
        self._server = server
        self._reject_state_mismatch = reject_state_mismatch
        self.pkce = pkce
        self.redirect_uri = redirect_uri
        self.authorization_url = authorization_url

    @classmethod
    async def start(
        cls,
        *,
        ports: tuple[int, ...],
        callback_path: str,
        authorization_url: AuthorizationUrlBuilder,
        errors: OAuthErrors,
        reject_state_mismatch: bool = False,
    ) -> LoopbackCallbackServer:
        pkce = PkceSecrets()
        holder: dict[str, LoopbackCallbackServer] = {}

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await holder['callback']._handle(reader, writer)

        server = await _bind_server(handle=handle, ports=ports, errors=errors)
        port = cast(tuple[str, int], server.sockets[0].getsockname())[1]
        redirect_uri = f'http://localhost:{port}{callback_path}'
        callback = cls(
            server=server,
            errors=errors,
            pkce=pkce,
            redirect_uri=redirect_uri,
            authorization_url=authorization_url(redirect_uri, pkce),
            reject_state_mismatch=reject_state_mismatch,
        )
        holder['callback'] = callback

        return callback

    async def close(self) -> None:

        self._server.close()
        await self._server.wait_closed()
        await super().close()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            target = await _read_request_target(reader)
            status, message = await self._process_target(target)
        except ValueError:
            status, message = 400, 'Invalid login callback.'

        await _write_response(writer, status=status, message=message)

    async def _process_target(self, target: str) -> tuple[int, str]:
        parsed = urlsplit(target)
        if parsed.path != urlsplit(self.redirect_uri).path:
            return 404, 'Not found.'

        query = parse_qs(parsed.query)
        state_matches = self.pkce.matches_state(_get_single_value(query, 'state'))
        if (
            state_matches
            and _get_single_value(query, 'error') is not None
            or not state_matches
            and self._reject_state_mismatch
        ):
            self.fail(self._errors.build_rejected_error('browser login was rejected'))
            return 400, 'Login was rejected. Return to the application.'
        if not state_matches:
            return 400, 'Invalid login state.'

        code = _get_single_value(query, 'code')
        if code is None:
            self.fail(self._errors('browser login did not return an authorization code'))
            return 400, 'Missing authorization code.'

        return await self.submit(code)


async def _bind_server(
    *,
    handle: Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]],
    ports: tuple[int, ...],
    errors: OAuthErrors,
) -> asyncio.Server:
    for port in ports:
        try:
            return await asyncio.start_server(handle, host='127.0.0.1', port=port, limit=8192)
        except OSError:
            continue

    raise errors('browser login could not start its local callback server')


async def _read_request_target(reader: asyncio.StreamReader) -> str:
    request_line = (await reader.readline()).decode('ascii')
    method, target, version = request_line.rstrip('\r\n').split(' ')
    if method != 'GET' or version not in {'HTTP/1.0', 'HTTP/1.1'}:
        raise ValueError

    while True:
        header = await reader.readline()
        if header in {b'', b'\n', b'\r\n'}:
            break

    return target


async def _write_response(writer: asyncio.StreamWriter, *, status: int, message: str) -> None:
    reason = {200: 'OK', 400: 'Bad Request', 404: 'Not Found', 500: 'Internal Server Error', 503: 'Unavailable'}[status]
    body = message.encode()
    headers = (
        f'HTTP/1.1 {status} {reason}\r\n'
        'Content-Type: text/plain; charset=utf-8\r\n'
        f'Content-Length: {len(body)}\r\n'
        'Connection: close\r\n\r\n'
    ).encode()
    writer.write(headers + body)
    await writer.drain()
    writer.close()
    await writer.wait_closed()


def _get_single_value(query: dict[str, list[str]], key: str) -> str | None:
    values = query.get(key)

    return values[0] if values and values[0] else None
