import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx2

from ovid_core.adapters.pydantic_ai import ClaudeSubscriptionModelFactory
from ovid_core.claude import ClaudeAuth, ClaudeCodeIdentity, ClaudeTokens, MemoryClaudeTokenStore
from tests.support.helpers import create_oauth_client, make_claude_tokens


Handler = Callable[[httpx2.Request], httpx2.Response]
_USAGE = {'input_tokens': 10, 'output_tokens': 5}


def _build_message(content: list[dict[str, Any]], stop_reason: str | None) -> dict[str, Any]:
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


def build_message_response(*blocks: dict[str, Any], stop_reason: str = 'end_turn') -> httpx2.Response:
    return httpx2.Response(200, json=_build_message(list(blocks), stop_reason))


def build_text_block(text: str) -> dict[str, Any]:
    return {'type': 'text', 'text': text}


def build_tool_block(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {'type': 'tool_use', 'id': 'toolu_1', 'name': name, 'input': arguments}


def build_message_stream_response(block: dict[str, Any], *, stop_reason: str = 'end_turn') -> httpx2.Response:
    if block['type'] == 'tool_use':
        start = {**block, 'input': {}}
        delta = {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}
    else:
        start = {'type': 'text', 'text': ''}
        delta = {'type': 'text_delta', 'text': block['text']}
    return _build_stream_response(
        {'type': 'content_block_start', 'index': 0, 'content_block': start},
        {'type': 'content_block_delta', 'index': 0, 'delta': delta},
        {'type': 'content_block_stop', 'index': 0},
        stop_reason=stop_reason,
    )


def build_blocks_stream_response(*blocks: dict[str, Any], stop_reason: str = 'end_turn') -> httpx2.Response:
    """Stream each block whole in its `content_block_start` event."""
    return _build_stream_response(
        *(
            event
            for index, block in enumerate(blocks)
            for event in (
                {'type': 'content_block_start', 'index': index, 'content_block': block},
                {'type': 'content_block_stop', 'index': index},
            )
        ),
        stop_reason=stop_reason,
    )


def _build_stream_response(*block_events: dict[str, Any], stop_reason: str) -> httpx2.Response:
    events = (
        {'type': 'message_start', 'message': _build_message([], None)},
        *block_events,
        {'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': _USAGE},
        {'type': 'message_stop'},
    )
    content = ''.join(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n' for event in events)

    return httpx2.Response(200, text=content, headers={'content-type': 'text/event-stream'})


def build_claude_error_response(status_code: int, message: str = 'failed', **headers: str) -> httpx2.Response:
    return httpx2.Response(
        status_code,
        json={'type': 'error', 'error': {'type': 'invalid_request_error', 'message': message}},
        headers={key.replace('_', '-'): value for key, value in headers.items()},
    )


def build_refreshed_tokens_response(request: httpx2.Request) -> httpx2.Response:
    del request
    return httpx2.Response(
        200,
        json={'access_token': 'sk-ant-oat01-new', 'refresh_token': 'sk-ant-ort01-new', 'expires_in': 3600},
    )


@asynccontextmanager
async def open_claude_factory(
    backend: Handler,
    *,
    tokens: ClaudeTokens | None = None,
    oauth: Handler = build_refreshed_tokens_response,
    identity: ClaudeCodeIdentity | None = None,
) -> AsyncGenerator[tuple[ClaudeSubscriptionModelFactory, MemoryClaudeTokenStore]]:
    store = MemoryClaudeTokenStore()
    await store.save(tokens or make_claude_tokens())
    async with create_oauth_client(oauth) as client, ClaudeAuth(store=store, http_client=client) as auth:
        factory = ClaudeSubscriptionModelFactory(
            auth=auth,
            backend_transport=httpx2.MockTransport(backend),
            identity=identity,
        )
        yield factory, store
