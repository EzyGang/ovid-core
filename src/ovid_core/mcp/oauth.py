import asyncio
import time
from collections.abc import AsyncGenerator
from typing import Never

import httpx2
from mcp.client.auth import OAuthClientProvider
from mcp.shared._httpx_utils import request_within_origin
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from mcp.shared.inbound import MCP_PROTOCOL_VERSION_HEADER
from pydantic import AnyUrl, Field, SecretStr

from ovid_core._cancellation import run_to_completion
from ovid_core.mcp.errors import MCPSignInRequiredError
from ovid_core.mcp.models import MCPHTTPTransportConfig, MCPOAuthConfig
from ovid_core.models import BaseModel
from ovid_core.oauth.refresh import REFRESH_TIMEOUT_SECONDS
from ovid_core.oauth.store import TokenSnapshot, TokenStore


class MCPOAuthRecord(BaseModel):
    server_url: str = Field(min_length=1)
    access_token: SecretStr | None = Field(default=None, repr=False)
    refresh_token: SecretStr | None = Field(default=None, repr=False)
    scope: str | None = None
    expires_at: float | None = None
    client_id: str | None = None
    client_secret: SecretStr | None = Field(default=None, repr=False)
    client_id_issued_at: int | None = None
    client_secret_expires_at: int | None = None
    token_endpoint_auth_method: str | None = None
    redirect_uris: tuple[str, ...] = ()
    issuer: str | None = None


class MCPTokenStorage:
    """A sign-in passes its `redirect_uri`, so it starts without tokens and registers again
    when the stored client does not allow that address, because the loopback port can change."""

    def __init__(
        self,
        store: TokenStore[MCPOAuthRecord],
        *,
        server_url: str,
        client: OAuthClientInformationFull | None = None,
        redirect_uri: str | None = None,
    ) -> None:
        self._store = store
        self._server_url = server_url
        self._client = client
        self._redirect_uri = redirect_uri
        self._snapshot: TokenSnapshot[MCPOAuthRecord] | None = None

    async def get_tokens(self) -> OAuthToken | None:
        record = await self._load()
        if record.access_token is None or self._redirect_uri is not None:
            return None

        return OAuthToken(
            access_token=record.access_token.get_secret_value(),
            refresh_token=None if record.refresh_token is None else record.refresh_token.get_secret_value(),
            scope=record.scope,
            expires_in=None if record.expires_at is None else int(record.expires_at - time.time()),
        )

    async def set_tokens(self, tokens: OAuthToken) -> None:
        await self._save(
            access_token=SecretStr(tokens.access_token),
            refresh_token=None if tokens.refresh_token is None else SecretStr(tokens.refresh_token),
            scope=tokens.scope,
            expires_at=None if tokens.expires_in is None else time.time() + tokens.expires_in,
        )

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        record = await self._load()
        if self._client is not None:
            return self._client
        if record.client_id is None or (
            self._redirect_uri is not None and self._redirect_uri not in record.redirect_uris
        ):
            return None

        return OAuthClientInformationFull(
            client_id=record.client_id,
            client_secret=None if record.client_secret is None else record.client_secret.get_secret_value(),
            client_id_issued_at=record.client_id_issued_at,
            client_secret_expires_at=record.client_secret_expires_at,
            token_endpoint_auth_method=record.token_endpoint_auth_method,
            redirect_uris=[AnyUrl(uri) for uri in record.redirect_uris],
            issuer=record.issuer,
        )

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        secret = client_info.client_secret
        await self._save(
            client_id=client_info.client_id,
            client_secret=None if secret is None else SecretStr(secret),
            client_id_issued_at=client_info.client_id_issued_at,
            client_secret_expires_at=client_info.client_secret_expires_at,
            token_endpoint_auth_method=client_info.token_endpoint_auth_method,
            redirect_uris=tuple(str(uri) for uri in client_info.redirect_uris or ()),
            issuer=client_info.issuer,
        )

    async def has_changed(self) -> bool:
        """Tell whether another writer changed the store after the last access of this storage."""
        current = await self._store.load_snapshot()

        return self._snapshot is not None and self._snapshot.revision != current.revision

    async def _load(self) -> MCPOAuthRecord:
        self._snapshot = await self._store.load_snapshot()

        return self._get_record(self._snapshot)

    async def _save(self, **changes: SecretStr | str | float | tuple[str, ...] | None) -> None:
        # A lost race keeps the record of the other writer, because its tokens are newer.
        snapshot = self._snapshot or await self._store.load_snapshot()
        await self._store.compare_and_swap(snapshot.revision, self._get_record(snapshot).model_copy(update=changes))
        self._snapshot = await self._store.load_snapshot()

    def _get_record(self, snapshot: TokenSnapshot[MCPOAuthRecord]) -> MCPOAuthRecord:
        record = snapshot.tokens
        if record is None or record.server_url != self._server_url:
            return MCPOAuthRecord(server_url=self._server_url)

        return record


class _ConnectionAuth(OAuthClientProvider):
    def __init__(
        self, *, server_id: str, server_url: str, storage: MCPTokenStorage, metadata: OAuthClientMetadata
    ) -> None:
        async def refuse_sign_in(*_: str) -> Never:
            raise MCPSignInRequiredError(server_id)

        super().__init__(
            server_url, metadata, storage, redirect_handler=refuse_sign_in, callback_handler=refuse_sign_in
        )
        self._server_id = server_id
        self._storage = storage

    async def _initialize(self) -> None:
        await super()._initialize()
        tokens = self.context.current_tokens
        if tokens is not None:
            self.context.update_token_expiry(tokens)

    async def _auth_flow(self, request: httpx2.Request) -> AsyncGenerator[httpx2.Request, httpx2.Response]:
        # Read the store for each request, so a sign-in in another process reaches an open connection.
        self._initialized = False
        refreshed = False
        while True:
            await self._refresh_expired_token(request)
            flow = super()._auth_flow(request)
            try:
                outgoing = await anext(flow)
                while True:
                    response = yield outgoing
                    if outgoing is request and response.status_code == 401:
                        break
                    outgoing = await flow.asend(response)
            except StopAsyncIteration:
                return
            finally:
                await flow.aclose()
            if await self._storage.has_changed():
                self._initialized = False
                continue
            if refreshed or not self.context.can_refresh_token():
                raise MCPSignInRequiredError(self._server_id)
            refreshed = True
            self.context.token_expiry_time = time.time() - 1

    async def _refresh_expired_token(self, request: httpx2.Request) -> None:
        async with self.context.lock:
            if not self._initialized:
                await self._initialize()
            if self.context.is_token_valid() or not self.context.can_refresh_token():
                return

            self.context.protocol_version = request.headers.get(MCP_PROTOCOL_VERSION_HEADER)
            await run_to_completion(self._send_refresh(await self._refresh_token()))

    async def _send_refresh(self, refresh: httpx2.Request) -> None:
        # The client of the connection drops the answer when the run is cancelled, so this request has its own client.
        try:
            async with asyncio.timeout(REFRESH_TIMEOUT_SECONDS), httpx2.AsyncClient(timeout=None) as client:
                response = await request_within_origin(
                    client, refresh.method, refresh.url, headers=refresh.headers, content=refresh.content
                )
        except TimeoutError:
            raise httpx2.ReadTimeout('Token refresh timed out', request=refresh) from None
        await self._handle_refresh_response(response)


def build_connection_auth(
    server_id: str,
    transport: MCPHTTPTransportConfig,
    store: TokenStore[MCPOAuthRecord],
    *,
    client_secret: SecretStr | None = None,
) -> httpx2.Auth:
    # A connection never registers a client, so the redirect address only fills the required metadata.
    redirect_uri = 'http://localhost/callback'
    server_url = str(transport.url)
    storage = MCPTokenStorage(
        store,
        server_url=server_url,
        client=build_configured_client(transport.oauth, client_secret=client_secret, redirect_uri=redirect_uri),
    )

    return _ConnectionAuth(
        server_id=server_id,
        server_url=server_url,
        storage=storage,
        metadata=build_client_metadata(transport.oauth, redirect_uri=redirect_uri),
    )


def build_client_metadata(oauth: MCPOAuthConfig, *, redirect_uri: str) -> OAuthClientMetadata:
    return OAuthClientMetadata(
        redirect_uris=[AnyUrl(redirect_uri)],
        client_name=oauth.client_name,
        scope=' '.join(oauth.scopes) or None,
    )


def build_configured_client(
    oauth: MCPOAuthConfig, *, client_secret: SecretStr | None, redirect_uri: str
) -> OAuthClientInformationFull | None:
    if oauth.client_id is None:
        return None

    return OAuthClientInformationFull(
        client_id=oauth.client_id,
        client_secret=None if client_secret is None else client_secret.get_secret_value(),
        token_endpoint_auth_method='none' if client_secret is None else 'client_secret_post',
        redirect_uris=[AnyUrl(redirect_uri)],
    )
