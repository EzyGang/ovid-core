import base64
import json
import time
from collections.abc import Callable
from urllib.parse import urlsplit
from uuid import UUID

import httpx2
from pydantic import JsonValue, SecretStr, TypeAdapter

from ovid_core.claude import ClaudeTokens
from ovid_core.codex import CodexTokens, MemoryCodexTokenStore
from ovid_core.runtime import ConversationId, RunId
from ovid_core.usage import RequestUsage


RUN_ID = RunId(UUID('00000000-0000-0000-0000-000000000001'))
CONVERSATION_ID = ConversationId(UUID('00000000-0000-0000-0000-000000000002'))


_JSON_OBJECT_ADAPTER = TypeAdapter(dict[str, JsonValue])


async def create_codex_store(tokens: CodexTokens) -> MemoryCodexTokenStore:
    store = MemoryCodexTokenStore()
    await store.save(tokens)
    return store


def make_jwt(payload: dict[str, JsonValue]) -> str:
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip('=')
    return f'header.{encoded}.signature'


def make_codex_tokens(*, expired: bool = False, suffix: str = 'old') -> CodexTokens:
    expires_at = int(time.time()) - 1 if expired else int(time.time()) + 3600
    return CodexTokens(
        id_token=SecretStr(
            make_jwt({'https://api.openai.com/auth': {'chatgpt_account_id': 'account-1'}, 'token': suffix})
        ),
        access_token=SecretStr(make_jwt({'exp': expires_at, 'token': suffix})),
        refresh_token=SecretStr(f'refresh-{suffix}'),
    )


def build_codex_token_response(tokens: CodexTokens | None = None) -> httpx2.Response:
    tokens = tokens or make_codex_tokens()

    return httpx2.Response(
        200,
        json={
            'id_token': tokens.id_token.get_secret_value(),
            'access_token': tokens.access_token.get_secret_value(),
            'refresh_token': tokens.refresh_token.get_secret_value(),
        },
    )


def build_codex_stream_response(text: str) -> httpx2.Response:
    response = {
        'id': 'resp_1',
        'created_at': time.time(),
        'model': 'gpt-5-codex',
        'object': 'response',
        'output': [],
        'parallel_tool_calls': True,
        'tool_choice': 'auto',
        'tools': [],
        'status': 'completed',
    }
    events = (
        {'type': 'response.created', 'sequence_number': 0, 'response': response},
        {
            'type': 'response.output_text.delta',
            'sequence_number': 1,
            'item_id': 'message_1',
            'output_index': 0,
            'content_index': 0,
            'delta': text,
            'logprobs': [],
        },
        {'type': 'response.completed', 'sequence_number': 2, 'response': response},
    )
    content = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)

    return httpx2.Response(200, text=content, headers={'content-type': 'text/event-stream'})


def make_claude_tokens(
    *, expired: bool = False, suffix: str = 'old', account_id: str | None = 'account-1'
) -> ClaudeTokens:
    return ClaudeTokens(
        access_token=SecretStr(f'sk-ant-oat01-{suffix}'),
        refresh_token=SecretStr(f'sk-ant-ort01-{suffix}'),
        expires_at=time.time() + (200 if expired else 3600),
        account_id=account_id,
        email='user@example.com',
        organization_id='organization-1',
        organization_name='Organization',
        scopes=('user:inference', 'user:profile'),
    )


def parse_json_body(request: httpx2.Request) -> dict[str, JsonValue]:
    return _JSON_OBJECT_ADAPTER.validate_json(request.content)


def create_oauth_client(handler: Callable[[httpx2.Request], httpx2.Response]) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


async def send_callback(redirect_uri: str, **params: str) -> httpx2.Response:
    """Call the local callback server of a browser login, as the browser does."""
    redirect = urlsplit(redirect_uri)
    async with httpx2.AsyncClient(trust_env=False) as client:
        return await client.get(redirect._replace(netloc=f'127.0.0.1:{redirect.port}').geturl(), params=params)


def fail_to_connect(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError('endpoint unreachable', request=request)


def make_request_usage(*, input_tokens: int = 10, output_tokens: int = 5) -> RequestUsage:
    return RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens)
