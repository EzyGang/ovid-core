from __future__ import annotations

import asyncio
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast
from urllib.parse import parse_qs, urlsplit

from ovid_core.errors import AuthenticationError
from ovid_core.oauth.errors import OAuthErrors


_CANCELLED_ANSWER = (503, 'Login cancelled. Return to the application.')


@dataclass(frozen=True, slots=True)
class CodeSubmission:
    code: str
    response: asyncio.Future[tuple[int, str]]
    state: str | None = None
    iss: str | None = None

    def finish(self, *, success: bool) -> None:
        if self.response.done():
            return

        status = 200 if success else 500
        message = (
            'Login complete. You can close this window.' if success else 'Login failed. Return to the application.'
        )
        self.response.set_result((status, message))


class CodeSubmissions:
    def __init__(self, *, errors: OAuthErrors) -> None:
        self._errors = errors
        self._submissions: asyncio.Queue[CodeSubmission | AuthenticationError] = asyncio.Queue()
        self._pending: set[asyncio.Future[tuple[int, str]]] = set()
        self._closed = False

    async def wait_for_submission(self) -> CodeSubmission:
        result = await self._submissions.get()

        if isinstance(result, AuthenticationError):
            raise result

        return result

    def fail(self, error: AuthenticationError) -> None:
        self._submissions.put_nowait(error)

    async def submit(self, code: str, *, state: str | None = None, iss: str | None = None) -> tuple[int, str]:
        if self._closed:
            return _CANCELLED_ANSWER

        response = asyncio.get_running_loop().create_future()
        self._pending.add(response)
        self._submissions.put_nowait(CodeSubmission(code=code, response=response, state=state, iss=iss))
        try:
            return await response
        finally:
            self._pending.discard(response)

    async def close(self) -> None:
        self._closed = True
        for response in self._pending:
            if not response.done():
                response.set_result(_CANCELLED_ANSWER)
        self.fail(self._errors('login was cancelled'))


class LoopbackCallbackServer(CodeSubmissions):
    def __init__(
        self,
        *,
        server: asyncio.Server,
        errors: OAuthErrors,
        redirect_uri: str,
        reject_state_mismatch: bool,
    ) -> None:
        super().__init__(errors=errors)
        self._server = server
        self._reject_state_mismatch = reject_state_mismatch
        self._state: str | None = None
        self._reading: set[asyncio.Task[None]] = set()
        self.redirect_uri = redirect_uri

    @classmethod
    async def start(
        cls,
        *,
        ports: tuple[int, ...],
        callback_path: str,
        errors: OAuthErrors,
        reject_state_mismatch: bool = False,
    ) -> LoopbackCallbackServer:
        holder: dict[str, LoopbackCallbackServer] = {}

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await holder['callback']._handle(reader, writer)

        server = await _bind_server(handle=handle, ports=ports, errors=errors)
        port = cast(tuple[str, int], server.sockets[0].getsockname())[1]
        callback = cls(
            server=server,
            errors=errors,
            redirect_uri=f'http://localhost:{port}{callback_path}',
            reject_state_mismatch=reject_state_mismatch,
        )
        holder['callback'] = callback

        return callback

    def expect_state(self, state: str) -> None:
        self._state = state

    async def submit_redirect_url(self, url: str) -> tuple[int, str]:
        return await self._process_target(parse_redirect_url(url, redirect_uri=self.redirect_uri, errors=self._errors))

    async def close(self) -> None:
        self._server.close()
        await super().close()
        for task in self._reading:
            task.cancel()
        # This waits for each open connection, so each of them must have an answer or a cancelled reader before.
        await self._server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if self._closed:
            writer.close()
            return

        try:
            target = await self._read_target(reader)
            status, message = await self._process_target(target)
        except ValueError:
            status, message = 400, 'Invalid login callback.'

        await _write_response(writer, status=status, message=message)

    async def _read_target(self, reader: asyncio.StreamReader) -> str:
        task = cast(asyncio.Task[None], asyncio.current_task())
        self._reading.add(task)
        try:
            return await _read_request_target(reader)
        finally:
            self._reading.discard(task)

    async def _process_target(self, target: str) -> tuple[int, str]:
        parsed = urlsplit(target)
        if parsed.path != urlsplit(self.redirect_uri).path:
            return 404, 'Not found.'

        query = parse_qs(parsed.query)
        state = _get_single_value(query, 'state')
        state_matches = self._state is not None and state is not None and secrets.compare_digest(state, self._state)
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

        return await self.submit(code, state=state, iss=_get_single_value(query, 'iss'))


def parse_redirect_url(url: str, *, redirect_uri: str, errors: OAuthErrors) -> str:
    callback = urlsplit(url)
    expected = urlsplit(redirect_uri)
    if (
        (callback.scheme, callback.netloc, callback.path) != (expected.scheme, expected.netloc, expected.path)
        or not callback.query
        or callback.fragment
    ):
        raise errors('callback URL does not match the pending login')

    return f'{callback.path}?{callback.query}'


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
