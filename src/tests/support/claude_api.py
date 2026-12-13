import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx2

from ovid_core.adapters.pydantic_ai import ClaudeSubscriptionModelFactory
from ovid_core.claude import ClaudeAuth, ClaudeCodeIdentity, ClaudeTokens, MemoryClaudeTokenStore
from tests.support.helpers import make_claude_tokens, oauth_client


Handler = Callable[[httpx2.Request], httpx2.Response]
_USAGE = {'input_tokens': 10, 'output_tokens': 5}


def _message(content: list[dict[str, Any]], stop_reason: str | None) -> dict[str, Any]:
    return {
        'id': 'msg_1',
        'type': 'message',
        'role': 'assistant',
        'model': 'claude-sonnet-5',
        'content': content,
        'stop_reason': stop_reason,
        'stop_sequence': None,
        'usage': _USAGE,
    }


def message_json(block: dict[str, Any], *, stop_reason: str = 'end_turn') -> httpx2.Response:
    return httpx2.Response(200, json=_message([block], stop_reason))


def text_block(text: str) -> dict[str, Any]:
    return {'type': 'text', 'text': text}


def tool_block(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {'type': 'tool_use', 'id': 'toolu_1', 'name': name, 'input': arguments}


def message_stream(block: dict[str, Any], *, stop_reason: str = 'end_turn') -> httpx2.Response:
    if block['type'] == 'tool_use':
        start = {**block, 'input': {}}
        delta = {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}
    else:
        start = {'type': 'text', 'text': ''}
        delta = {'type': 'text_delta', 'text': block['text']}
    events = (
        {'type': 'message_start', 'message': _message([], None)},
        {'type': 'content_block_start', 'index': 0, 'content_block': start},
        {'type': 'content_block_delta', 'index': 0, 'delta': delta},
        {'type': 'content_block_stop', 'index': 0},
        {'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': _USAGE},
        {'type': 'message_stop'},
    )
    content = ''.join(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n' for event in events)

    return httpx2.Response(200, text=content, headers={'content-type': 'text/event-stream'})


def claude_error(status_code: int, message: str = 'failed', **headers: str) -> httpx2.Response:
    return httpx2.Response(
        status_code,
        json={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': message}},
        headers={key.replace('_', '-'): value for key, value in headers.items()},
    )


def refreshed_tokens_response(request: httpx2.Request) -> httpx2.Response:
    del request
    return httpx2.Response(
        200,
        json={'access_token': 'sk-ant-oat01-new', 'refresh_token': 'sk-ant-ort01-new', 'expires_in': 3600},
    )


@asynccontextmanager
async def claude_factory(
    backend: Handler,
    *,
    tokens: ClaudeTokens | None = None,
    oauth: Handler = refreshed_tokens_response,
    identity: ClaudeCodeIdentity | None = None,
) -> AsyncGenerator[tuple[ClaudeSubscriptionModelFactory, MemoryClaudeTokenStore]]:
    store = MemoryClaudeTokenStore()
    await store.save(tokens or make_claude_tokens())
    async with oauth_client(oauth) as client, ClaudeAuth(store=store, http_client=client) as auth:
        factory = ClaudeSubscriptionModelFactory(
            auth=auth,
            backend_transport=httpx2.MockTransport(backend),
            identity=identity,
        )
        yield factory, store
