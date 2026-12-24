import base64
import json
import time
from collections.abc import Callable
from uuid import UUID

import httpx2
from pydantic import JsonValue, SecretStr, TypeAdapter

from ovid_core.claude import ClaudeTokens
from ovid_core.codex import CodexTokens, CodexTokenSnapshot
from ovid_core.runtime import ConversationId, RunId
from ovid_core.usage import RequestUsage


RUN_ID = RunId(UUID('00000000-0000-0000-0000-000000000001'))
CONVERSATION_ID = ConversationId(UUID('00000000-0000-0000-0000-000000000002'))


_JSON_OBJECT_ADAPTER = TypeAdapter(dict[str, JsonValue])


class MemoryTokenStore:
    def __init__(self, tokens: CodexTokens | None = None) -> None:
        self.value = tokens
        self._revision = 0

    async def load(self) -> CodexTokens | None:
        return self.value

    async def save(self, tokens: CodexTokens) -> None:
        self.value = tokens
        self._revision += 1

    async def delete(self) -> None:
        self.value = None
        self._revision += 1

    async def load_snapshot(self) -> CodexTokenSnapshot:
        return CodexTokenSnapshot(revision=self._revision, tokens=self.value)

    async def compare_and_swap(self, expected_revision: int, tokens: CodexTokens) -> bool:
        if self._revision != expected_revision:
            return False
        await self.save(tokens)
        return True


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


def build_codex_token_response() -> httpx2.Response:
    tokens = make_codex_tokens()

    return httpx2.Response(
        200,
        json={
            'id_token': tokens.id_token.get_secret_value(),
            'access_token': tokens.access_token.get_secret_value(),
            'refresh_token': tokens.refresh_token.get_secret_value(),
        },
    )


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


def fail_to_connect(request: httpx2.Request) -> httpx2.Response:
    raise httpx2.ConnectError('endpoint unreachable', request=request)


def make_request_usage(*, input_tokens: int = 10, output_tokens: int = 5) -> RequestUsage:
    return RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens)
