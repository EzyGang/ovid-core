from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import httpx2
from pydantic import JsonValue

from ovid_core.claude import ClaudeAuth, ClaudeOAuthConfig, MemoryClaudeTokenStore
from tests.support.helpers import parse_json_body


TOKEN_URL = 'https://api.anthropic.example/v1/oauth/token'
REFRESH_URL = 'https://platform.claude.example/v1/oauth/token'
API_BASE_URL = 'https://api.anthropic.example'

type Responder = Callable[[httpx2.Request], httpx2.Response]


def build_claude_config(**overrides: float | tuple[int, ...]) -> ClaudeOAuthConfig:
    return ClaudeOAuthConfig.model_validate(
        {
            'token_url': TOKEN_URL,
            'refresh_token_url': REFRESH_URL,
            'api_base_url': API_BASE_URL,
            'callback_ports': (0,),
            'login_timeout_seconds': 5,
            **overrides,
        }
    )


def build_token_payload(*, suffix: str = 'new', identity: bool = True) -> dict[str, JsonValue]:
    payload: dict[str, JsonValue] = {
        'access_token': f'sk-ant-oat01-{suffix}',
        'refresh_token': f'sk-ant-ort01-{suffix}',
        'expires_in': 3600,
        'refresh_token_expires_in': 2592000,
        'scope': 'user:inference user:profile',
    }
    if identity:
        payload['account'] = {'uuid': 'account-1', 'email_address': 'user@example.com', 'extra': True}
        payload['organization'] = {'uuid': 'organization-1', 'name': 'Organization'}
    return payload


def build_bootstrap_payload() -> dict[str, JsonValue]:
    return {
        'oauth_account': {
            'account_uuid': 'bootstrap-account',
            'account_email': 'bootstrap@example.com',
            'organization_uuid': 'bootstrap-organization',
            'organization_name': 'Bootstrap',
        }
    }


@dataclass
class FakeClaudeServer:
    token: Responder = field(default=lambda _: httpx2.Response(200, json=build_token_payload()))
    refresh: Responder = field(default=lambda _: httpx2.Response(200, json=build_token_payload(suffix='refreshed')))
    bootstrap: Responder = field(default=lambda _: httpx2.Response(200, json=build_bootstrap_payload()))
    requests: list[httpx2.Request] = field(default_factory=list)

    def create_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._handle))

    def get_bodies(self, url: str) -> list[dict[str, JsonValue]]:
        return [parse_json_body(request) for request in self.requests if str(request.url) == url]

    def _handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if str(request.url) == TOKEN_URL:
            return self.token(request)
        if str(request.url) == REFRESH_URL:
            return self.refresh(request)
        return self.bootstrap(request)


@asynccontextmanager
async def open_claude_auth(server: FakeClaudeServer, store: MemoryClaudeTokenStore) -> AsyncGenerator[ClaudeAuth]:
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        yield auth
