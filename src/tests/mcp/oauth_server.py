import asyncio
import base64
import hashlib
import secrets
import socket
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from urllib.parse import urlencode

import httpx2
import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send


_RESOURCES = tuple(
    types.Resource(uri=f'test://doc/{index}', name=f'doc-{index}', mime_type='text/plain') for index in range(3)
)
_PAGE_SIZE = 2


@dataclass
class FakeOAuthServer:
    base_url: str
    refuse_refresh: bool = False
    require_scope: bool = False
    expires_in: int = 3600
    clients: dict[str, dict[str, str | list[str]]] = field(default_factory=dict)
    codes: dict[str, dict[str, str]] = field(default_factory=dict)
    access_tokens: set[str] = field(default_factory=set)
    refresh_tokens: set[str] = field(default_factory=set)
    grants: list[str] = field(default_factory=list)
    token_requested: asyncio.Event = field(default_factory=asyncio.Event)
    can_answer_token: asyncio.Event = field(default_factory=asyncio.Event)
    before_refusal: Callable[[], Awaitable[None]] | None = None

    @property
    def issuer(self) -> str:
        return f'{self.base_url}/'

    @property
    def mcp_url(self) -> str:
        return f'{self.base_url}/mcp'

    async def authorize(self, url: str) -> str:
        async with httpx2.AsyncClient() as client:
            response = await client.get(url)
        return response.headers['location']

    async def protected_resource(self, request: Request) -> Response:
        return JSONResponse({'resource': self.mcp_url, 'authorization_servers': [self.issuer]})

    async def metadata(self, request: Request) -> Response:
        return JSONResponse(
            {
                'issuer': self.issuer,
                'authorization_endpoint': f'{self.base_url}/authorize',
                'token_endpoint': f'{self.base_url}/token',
                'registration_endpoint': f'{self.base_url}/register',
                'response_types_supported': ['code'],
                'grant_types_supported': ['authorization_code', 'refresh_token'],
                'code_challenge_methods_supported': ['S256'],
                'token_endpoint_auth_methods_supported': ['client_secret_post'],
                'authorization_response_iss_parameter_supported': True,
            }
        )

    async def register(self, request: Request) -> Response:
        body = await request.json()
        client_id = f'client-{len(self.clients)}'
        client = {
            'client_id': client_id,
            'client_secret': secrets.token_urlsafe(16),
            'redirect_uris': body['redirect_uris'],
            'token_endpoint_auth_method': 'client_secret_post',
            'grant_types': ['authorization_code', 'refresh_token'],
        }
        self.clients[client_id] = client
        return JSONResponse(client, status_code=201)

    async def authorize_endpoint(self, request: Request) -> Response:
        query = request.query_params
        client = self.clients[query['client_id']]
        assert query['redirect_uri'] in client['redirect_uris']
        assert query['code_challenge_method'] == 'S256'
        code = secrets.token_urlsafe(16)
        self.codes[code] = {
            'client_id': query['client_id'],
            'redirect_uri': query['redirect_uri'],
            'challenge': query['code_challenge'],
        }
        location = f'{query["redirect_uri"]}?{urlencode({"code": code, "state": query["state"], "iss": self.issuer})}'
        return RedirectResponse(location, status_code=302)

    async def token(self, request: Request) -> Response:
        form = await request.form()
        self.grants.append(str(form['grant_type']))
        client = self.clients[str(form['client_id'])]
        assert form['client_secret'] == client['client_secret']
        if form['grant_type'] == 'authorization_code':
            grant = self.codes.pop(str(form['code']))
            verifier = hashlib.sha256(str(form['code_verifier']).encode()).digest()
            assert base64.urlsafe_b64encode(verifier).decode().rstrip('=') == grant['challenge']
            assert form['redirect_uri'] == grant['redirect_uri']
        elif self.refuse_refresh or form['refresh_token'] not in self.refresh_tokens:
            if self.before_refusal is not None:
                await self.before_refusal()
            return JSONResponse({'error': 'invalid_grant'}, status_code=400)
        else:
            self.refresh_tokens.remove(str(form['refresh_token']))
        answer = JSONResponse(self._issue_tokens())
        self.token_requested.set()
        await self.can_answer_token.wait()
        return answer

    def _issue_tokens(self) -> dict[str, str | int]:
        access, refresh = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
        self.access_tokens.add(access)
        self.refresh_tokens.add(refresh)
        return {'access_token': access, 'refresh_token': refresh, 'token_type': 'Bearer', 'expires_in': self.expires_in}


def _build_mcp_server() -> Server:
    async def list_tools(context: object, params: types.PaginatedRequestParams | None) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool(name='whoami', input_schema={'type': 'object'})])

    async def call_tool(context: object, params: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[types.TextContent(text='signed in')])

    async def list_resources(context: object, params: types.PaginatedRequestParams | None) -> types.ListResourcesResult:
        start = int(params.cursor) if params is not None and params.cursor is not None else 0
        end = start + _PAGE_SIZE
        return types.ListResourcesResult(
            resources=list(_RESOURCES[start:end]), next_cursor=str(end) if end < len(_RESOURCES) else None
        )

    async def list_resource_templates(
        context: object, params: types.PaginatedRequestParams | None
    ) -> types.ListResourceTemplatesResult:
        template = types.ResourceTemplate(uri_template='test://doc/{index}', name='doc', mime_type='text/plain')
        return types.ListResourceTemplatesResult(resource_templates=[template])

    async def read_resource(context: object, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
        image = base64.b64encode(b'\x89PNG').decode()
        contents = {
            'test://doc/0': [types.TextResourceContents(uri=params.uri, text='first document', mime_type='text/plain')],
            'test://mixed': [
                types.TextResourceContents(uri=params.uri, text='caption'),
                types.BlobResourceContents(uri=params.uri, blob=image, mime_type='image/png'),
                types.BlobResourceContents(uri=params.uri, blob=base64.b64encode(b'raw').decode()),
            ],
        }
        return types.ReadResourceResult(contents=contents[params.uri])

    return Server(
        'ovid-core-oauth-test',
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_resources=list_resources,
        on_list_resource_templates=list_resource_templates,
        on_read_resource=read_resource,
    )


def _require_token(app: ASGIApp, fake: FakeOAuthServer) -> ASGIApp:
    async def guarded(scope: Scope, receive: Receive, send: Send) -> None:
        if scope['type'] == 'http' and scope['path'].startswith('/mcp'):
            headers = dict(scope['headers'])
            token = headers.get(b'authorization', b'').decode().removeprefix('Bearer ')
            if token not in fake.access_tokens or fake.require_scope:
                metadata = f'{fake.base_url}/.well-known/oauth-protected-resource/mcp'
                status = 403 if fake.require_scope else 401
                error = ', error="insufficient_scope", scope="admin"' if fake.require_scope else ''
                challenge = f'Bearer resource_metadata="{metadata}"{error}'
                response = Response(status_code=status, headers={'WWW-Authenticate': challenge})
                await response(scope, receive, send)
                return
        await app(scope, receive, send)

    return guarded


@asynccontextmanager
async def serve_fake_oauth_server() -> AsyncGenerator[FakeOAuthServer]:
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    fake = FakeOAuthServer(base_url=f'http://127.0.0.1:{sock.getsockname()[1]}')
    fake.can_answer_token.set()
    routes = [
        Route('/.well-known/oauth-protected-resource/mcp', fake.protected_resource),
        Route('/.well-known/oauth-authorization-server', fake.metadata),
        Route('/register', fake.register, methods=['POST']),
        Route('/authorize', fake.authorize_endpoint),
        Route('/token', fake.token, methods=['POST']),
    ]
    app = _build_mcp_server().streamable_http_app(custom_starlette_routes=routes)
    server = uvicorn.Server(uvicorn.Config(_require_token(app, fake), log_level='warning'))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield fake
    finally:
        fake.can_answer_token.set()
        server.should_exit = True
        await task
