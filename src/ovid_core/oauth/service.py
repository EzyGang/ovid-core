from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from types import TracebackType
from typing import Any, ClassVar, Protocol, Self

import httpx2

from ovid_core.models import BaseModel
from ovid_core.oauth.callback import LoopbackCallbackServer
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.login import BrowserLogin, OAuthLogin
from ovid_core.oauth.pkce import PkceSecrets
from ovid_core.oauth.refresh import TokenManager
from ovid_core.oauth.store import MemoryTokenStore, TokenStore


class OAuthServiceConfig(Protocol):
    @property
    @abstractmethod
    def callback_ports(self) -> tuple[int, ...]: ...

    @property
    @abstractmethod
    def login_timeout_seconds(self) -> float: ...

    @property
    @abstractmethod
    def refresh_window_seconds(self) -> float: ...


class OAuthService[Tokens: BaseModel, Config: OAuthServiceConfig](ABC):
    _errors: ClassVar[OAuthErrors]
    _keyring_service: ClassVar[str]

    def __init__(
        self,
        *,
        store: TokenStore[Tokens],
        http_client: httpx2.AsyncClient | None = None,
        config: Config | None = None,
    ) -> None:
        self._config = config or self._get_default_config()
        self._client = http_client or httpx2.AsyncClient()
        self._owns_client = http_client is None
        self._tokens = TokenManager(store=store, policy=self)
        self._login: OAuthLogin | None = None
        self._login_lock = asyncio.Lock()
        self._active = False
        self._closed = False

    @classmethod
    def create_persistent(
        cls,
        *,
        http_client: httpx2.AsyncClient | None = None,
        config: Config | None = None,
        service: str | None = None,
        account: str = 'default',
    ) -> Self:
        store = cls._create_keyring_store(service=service or cls._keyring_service, account=account)

        return cls(store=store, http_client=http_client, config=config)

    @classmethod
    def create_ephemeral(cls, *, http_client: httpx2.AsyncClient | None = None, config: Config | None = None) -> Self:
        return cls(store=MemoryTokenStore[Tokens](), http_client=http_client, config=config)

    @property
    def config(self) -> Config:
        return self._config

    async def __aenter__(self) -> Self:
        if self._closed:
            raise self._errors('authentication service is closed')
        if self._active:
            raise self._errors('authentication service is already active')

        self._active = True

        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc_value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        try:
            login = self._login
            if login is not None:
                await login.cancel()
        finally:
            self._active = False
            self._closed = True
            if self._owns_client:
                await self._client.aclose()

    async def logout(self) -> None:
        self._ensure_active()
        await self._tokens.logout()

    async def is_login_rejected(self) -> bool:
        return await self._tokens.is_login_rejected()

    async def _request_tokens(self, *, force_refresh: bool = False) -> Tokens:
        self._ensure_active()

        return await self._tokens.get_tokens(force_refresh=force_refresh)

    def _mark_rejected(self, tokens: Tokens) -> None:
        self._tokens.mark_rejected(tokens)

    async def _get_credential_revision(self) -> int:
        self._ensure_active()
        return (await self._tokens.load_snapshot()).revision

    async def _start_login[Login: OAuthLogin](self, create: Callable[[int], Awaitable[Login]]) -> Login:
        async with self._login_lock:
            self._ensure_active()
            if self._login is not None:
                raise self._errors.error_type(f'A {self._errors.label} login is already in progress')
            revision = (await self._tokens.load_snapshot()).revision
            login = await create(revision)
            self._login = login

            return login

    async def _start_browser_login[Login: BrowserLogin[Any]](
        self, login_type: type[Login], *, callback_path: str, reject_state_mismatch: bool
    ) -> Login:
        async def create(revision: int) -> Login:
            callback = await LoopbackCallbackServer.start(
                ports=self._config.callback_ports,
                callback_path=callback_path,
                errors=self._errors,
                reject_state_mismatch=reject_state_mismatch,
            )
            pkce = PkceSecrets()
            callback.expect_state(pkce.state)
            return login_type(
                auth=self,
                callback=callback,
                pkce=pkce,
                authorization_url=self._build_authorization_url(callback.redirect_uri, pkce),
                expected_revision=revision,
            )

        return await self._start_login(create)

    async def _save(self, tokens: Tokens, login: OAuthLogin) -> None:
        self._ensure_active()
        if login._cancelled or self._login is not login:
            raise self._errors('login was cancelled')
        await self._tokens.save(expected_revision=login._expected_revision, tokens=tokens)

    async def _release(self) -> None:
        async with self._login_lock:
            self._login = None

    def _ensure_active(self) -> None:
        if not self._active:
            raise self._errors('authentication service is not active')

    @classmethod
    @abstractmethod
    def _get_default_config(cls) -> Config: ...

    @classmethod
    @abstractmethod
    def _create_keyring_store(cls, *, service: str, account: str) -> TokenStore[Tokens]: ...

    @abstractmethod
    def _build_authorization_url(self, redirect_uri: str, pkce: PkceSecrets) -> str: ...

    @abstractmethod
    async def _exchange_code(self, *, code: str, redirect_uri: str, pkce: PkceSecrets) -> Tokens: ...

    @abstractmethod
    async def _refresh_tokens(self, tokens: Tokens) -> Tokens: ...

    @abstractmethod
    def _is_expiring_soon(self, tokens: Tokens) -> bool: ...

    @abstractmethod
    def _is_expired(self, tokens: Tokens) -> bool: ...
