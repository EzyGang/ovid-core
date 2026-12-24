import asyncio
import time
from abc import abstractmethod
from typing import Protocol

from ovid_core.errors import AuthenticationError, ErrorCode
from ovid_core.models import BaseModel
from ovid_core.oauth.errors import LoginEndedError, OAuthErrors
from ovid_core.oauth.store import TokenSnapshot, TokenStore


class RefreshPolicy[Tokens: BaseModel](Protocol):
    @property
    @abstractmethod
    def _errors(self) -> OAuthErrors: ...

    @abstractmethod
    async def _refresh_tokens(self, tokens: Tokens) -> Tokens: ...

    @abstractmethod
    def _is_expiring_soon(self, tokens: Tokens) -> bool: ...

    @abstractmethod
    def _is_expired(self, tokens: Tokens) -> bool: ...


class TokenManager[Tokens: BaseModel]:
    def __init__(self, *, store: TokenStore[Tokens], policy: RefreshPolicy[Tokens]) -> None:
        self._store = store
        self._policy = policy
        self._held_back: tuple[Tokens, float] | None = None
        self._rejected: Tokens | None = None
        self._lock = asyncio.Lock()

    async def get_tokens(self, *, force_refresh: bool = False) -> Tokens:
        async with self._lock:
            snapshot = await self._store.load_snapshot()
            tokens = self._require_tokens(snapshot)
            if not force_refresh and (not self._policy._is_expiring_soon(tokens) or self._is_held_back(tokens)):
                return tokens
            try:
                updated = await self._policy._refresh_tokens(tokens)
            except LoginEndedError as ended:
                return await self._end_login(snapshot.revision, ended.error)
            except AuthenticationError as error:
                if error.code is not ErrorCode.PROVIDER_UNAVAILABLE:
                    self.mark_rejected(tokens)
                if force_refresh or self._policy._is_expired(tokens):
                    raise
                self._held_back = (tokens, time.monotonic() + 10)
                return tokens
            if await self._store.compare_and_swap(snapshot.revision, updated):
                return updated
            return self._require_unexpired(await self._store.load_snapshot())

    def mark_rejected(self, tokens: Tokens) -> None:
        self._rejected = tokens

    async def is_login_rejected(self) -> bool:
        if self._rejected is None:
            return False
        return self._rejected == await self._store.load()

    async def load_snapshot(self) -> TokenSnapshot[Tokens]:
        return await self._store.load_snapshot()

    async def save(self, *, expected_revision: int, tokens: Tokens) -> None:
        commit = asyncio.create_task(self._store.compare_and_swap(expected_revision, tokens))
        try:
            saved = await asyncio.shield(commit)
        except asyncio.CancelledError:
            await commit
            raise
        if not saved:
            raise self._policy._errors('login was superseded')

    async def logout(self) -> None:
        await self._store.delete()

    async def _end_login(self, revision: int, error: AuthenticationError) -> Tokens:
        current = await self._store.load_snapshot()
        if current.revision != revision:
            return self._require_unexpired(current)

        await self._store.delete()
        raise error

    def _require_unexpired(self, snapshot: TokenSnapshot[Tokens]) -> Tokens:
        tokens = self._require_tokens(snapshot)
        if self._policy._is_expiring_soon(tokens):
            raise self._policy._errors('credentials changed during refresh')
        return tokens

    def _is_held_back(self, tokens: Tokens) -> bool:
        if self._held_back is None or self._policy._is_expired(tokens):
            return False
        held_tokens, retry_at = self._held_back
        return held_tokens == tokens and time.monotonic() < retry_at

    def _require_tokens(self, snapshot: TokenSnapshot[Tokens]) -> Tokens:
        if snapshot.tokens is None:
            raise self._policy._errors('subscription authentication is required')
        return snapshot.tokens
