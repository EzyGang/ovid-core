import asyncio
from collections.abc import Callable
from urllib.parse import parse_qs, urlsplit

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import AuthorizationCodeResult
from pydantic import SecretStr

from ovid_core.authentication.contracts import AuthenticationFlowSession
from ovid_core.authentication.models import (
    AuthenticationInteraction,
    AuthenticationSessionId,
    AuthenticationSessionStarted,
    AuthenticationSessionUpdate,
    BrowserAuthorizationAuthenticationInteraction,
)
from ovid_core.authentication.oauth import get_finished_interaction, get_task_interaction
from ovid_core.authentication.sessions import SignInSessions
from ovid_core.credentials.resolvers import CredentialResolver
from ovid_core.errors import AuthenticationError
from ovid_core.mcp.capability import resolve_credentials
from ovid_core.mcp.models import MCPHTTPTransportConfig, MCPServerConfig
from ovid_core.mcp.oauth import MCPOAuthRecord, MCPTokenStorage, build_client_metadata, build_configured_client
from ovid_core.oauth.callback import CodeSubmission, LoopbackCallbackServer
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.store import TokenStore


type MCPTokenStoreFactory = Callable[[MCPServerConfig], TokenStore[MCPOAuthRecord]]


class _MCPSignInSession:
    def __init__(
        self,
        *,
        server_id: str,
        transport: MCPHTTPTransportConfig,
        store: TokenStore[MCPOAuthRecord],
        resolver: CredentialResolver,
    ) -> None:
        self._transport = transport
        self._store = store
        self._resolver = resolver
        self._errors = OAuthErrors(
            label=f'MCP server {server_id} sign-in', error_type=AuthenticationError, rejected_type=AuthenticationError
        )
        self._callback: LoopbackCallbackServer | None = None
        self._submission: CodeSubmission | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> AuthenticationInteraction:
        if self._task is not None:
            raise AuthenticationError('Authentication session already started')

        oauth = self._transport.oauth
        credentials = await resolve_credentials(self._transport.headers.credentials, self._resolver)
        client_secret = None if oauth.client_secret is None else await self._resolver.resolve(oauth.client_secret)
        callback = await LoopbackCallbackServer.start(
            ports=(oauth.callback_port or 0,),
            callback_path='/callback',
            errors=self._errors,
            reject_state_mismatch=True,
        )
        self._callback = callback
        authorization_url: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        provider = self._build_provider(callback, authorization_url, client_secret)
        headers = {**self._transport.headers.plain, **{name: value.get_secret_value() for name, value in credentials}}
        self._task = asyncio.create_task(self._probe(provider, headers, callback))
        await asyncio.wait({authorization_url, self._task}, return_when=asyncio.FIRST_COMPLETED)
        if not authorization_url.done():
            return get_finished_interaction(self._task)

        return BrowserAuthorizationAuthenticationInteraction(
            url=authorization_url.result(), manual_input='callback_url'
        )

    async def poll(self) -> AuthenticationInteraction | None:
        return get_task_interaction(self._task)

    async def submit(self, value: SecretStr) -> AuthenticationInteraction:
        callback = self._callback
        task = self._task
        if callback is None or task is None or task.done():
            raise AuthenticationError('Authentication session is not waiting for input')

        await callback.submit_redirect_url(value.get_secret_value())
        await asyncio.wait({task})

        return get_finished_interaction(task)

    async def cancel(self) -> None:
        task = self._task
        if task is None:
            return

        task.cancel()
        await asyncio.wait({task})

    def _build_provider(
        self,
        callback: LoopbackCallbackServer,
        authorization_url: asyncio.Future[str],
        client_secret: SecretStr | None,
    ) -> OAuthClientProvider:
        oauth = self._transport.oauth
        server_url = str(self._transport.url)

        async def show_authorization_url(url: str) -> None:
            callback.expect_state(parse_qs(urlsplit(url).query)['state'][0])
            authorization_url.set_result(url)

        async def wait_for_code() -> AuthorizationCodeResult:
            submission = await callback.wait_for_submission()
            self._submission = submission
            return AuthorizationCodeResult(code=submission.code, state=submission.state, iss=submission.iss)

        storage = MCPTokenStorage(
            self._store,
            server_url=server_url,
            client=build_configured_client(oauth, client_secret=client_secret, redirect_uri=callback.redirect_uri),
            redirect_uri=callback.redirect_uri,
        )

        return OAuthClientProvider(
            server_url,
            build_client_metadata(oauth, redirect_uri=callback.redirect_uri),
            storage,
            redirect_handler=show_authorization_url,
            callback_handler=wait_for_code,
        )

    async def _probe(
        self, provider: OAuthClientProvider, headers: dict[str, str], callback: LoopbackCallbackServer
    ) -> None:
        success = False
        try:
            transport = StreamableHttpTransport(str(self._transport.url), headers=headers, auth=provider)
            async with Client(transport) as client:
                await client.list_tools()
            success = True
        finally:
            if self._submission is not None:
                self._submission.finish(success=success)
            await callback.close()


def create_mcp_sign_in_session(
    config: MCPServerConfig,
    store: TokenStore[MCPOAuthRecord],
    *,
    resolver: CredentialResolver,
) -> AuthenticationFlowSession:
    transport = config.transport
    if not isinstance(transport, MCPHTTPTransportConfig) or not transport.uses_oauth:
        raise AuthenticationError(f'MCP server {config.id} does not use OAuth sign-in')

    return _MCPSignInSession(server_id=config.id, transport=transport, store=store, resolver=resolver)


class MCPSignInService:
    """Sign a user in to MCP servers, with one active sign-in session for each server ID."""

    def __init__(self, *, token_stores: MCPTokenStoreFactory, credential_resolver: CredentialResolver) -> None:
        self._token_stores = token_stores
        self._resolver = credential_resolver
        self._sessions = SignInSessions()

    async def start(self, server: MCPServerConfig) -> AuthenticationSessionStarted:
        session = create_mcp_sign_in_session(server, self._token_stores(server), resolver=self._resolver)
        return await self._sessions.start(server.id, session)

    async def poll(self, session_id: AuthenticationSessionId) -> AuthenticationSessionUpdate:
        return await self._sessions.poll(session_id)

    async def submit(self, session_id: AuthenticationSessionId, value: SecretStr) -> AuthenticationSessionUpdate:
        return await self._sessions.submit(session_id, value)

    async def cancel(self, session_id: AuthenticationSessionId) -> str:
        """Cancel the session and return the ID of its server."""
        return await self._sessions.cancel(session_id)

    async def sign_out(self, server: MCPServerConfig) -> None:
        store = self._token_stores(server)
        await self._sessions.cancel_owner(server.id)
        await store.delete()
