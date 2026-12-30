import asyncio
import time
from collections.abc import Awaitable, Callable

from ovid_core._cancellation import run_to_completion
from ovid_core.errors import AuthenticationError, ErrorCode
from ovid_core.oauth.errors import LoginEndedError, OAuthErrors
from ovid_core.oauth.models import OAuthTokens
from ovid_core.oauth.store import ConditionalDeleteTokenStore, TokenSnapshot, TokenStore


REFRESH_TIMEOUT_SECONDS = 30
_OTHER_SAVE_SECONDS = 5


class TokenManager[Tokens: OAuthTokens]:
    def __init__(
        self,
        *,
        store: TokenStore[Tokens],
        errors: OAuthErrors,
        refresh: Callable[[Tokens], Awaitable[Tokens]],
        refresh_window_seconds: float,
    ) -> None:
        self._store = store
        self._errors = errors
        self._refresh = refresh
        self._refresh_window_seconds = refresh_window_seconds
        self._held_back: tuple[Tokens, float] | None = None
        self._rejected: Tokens | None = None
        self._lock = asyncio.Lock()

    async def get_tokens(self, *, force_refresh: bool = False) -> Tokens:
        async with self._lock:
            snapshot = await self._store.load_snapshot()
            tokens = self._require_tokens(snapshot)
            if not force_refresh and (not self._is_expiring_soon(tokens) or self._is_held_back(tokens)):
                return tokens
            try:
                # The provider can accept a refresh token only once, so a cancelled caller must not lose the answer.
                return await run_to_completion(self._renew(snapshot.revision, tokens, force_refresh=force_refresh))
            except LoginEndedError as ended:
                return await self._end_login(snapshot.revision, tokens, ended.error)

    def mark_rejected(self, tokens: Tokens) -> None:
        self._rejected = tokens

    async def is_login_rejected(self) -> bool:
        if self._rejected is None:
            return False
        return self._rejected == await self._store.load()

    async def load_snapshot(self) -> TokenSnapshot[Tokens]:
        return await self._store.load_snapshot()

    async def save(self, *, expected_revision: int, tokens: Tokens) -> None:
        if not await run_to_completion(self._store.compare_and_swap(expected_revision, tokens)):
            raise self._errors('login was superseded')

    async def logout(self) -> None:
        await self._store.delete()

    async def _renew(self, revision: int, tokens: Tokens, *, force_refresh: bool) -> Tokens:
        try:
            updated = await self._request_refresh(tokens)
        except AuthenticationError as error:
            if error.code is not ErrorCode.PROVIDER_UNAVAILABLE:
                self.mark_rejected(tokens)
            if force_refresh or tokens.is_expiring_soon(0):
                raise
            self._held_back = (tokens, time.monotonic() + 10)
            return tokens
        if await self._store.compare_and_swap(revision, updated):
            return updated
        return self._require_unexpired(await self._store.load_snapshot())

    async def _request_refresh(self, tokens: Tokens) -> Tokens:
        try:
            async with asyncio.timeout(REFRESH_TIMEOUT_SECONDS):
                return await self._refresh(tokens)
        except TimeoutError:
            raise self._errors.build_refresh_error() from None

    async def _end_login(self, revision: int, tokens: Tokens, error: AuthenticationError) -> Tokens:
        current = await self._wait_for_other_save(revision)
        if current.revision != revision:
            return self._require_unexpired(current)

        if not isinstance(self._store, ConditionalDeleteTokenStore):
            self.mark_rejected(tokens)
        elif not await run_to_completion(self._store.compare_and_delete(revision)):
            return self._require_unexpired(await self._store.load_snapshot())
        raise error

    async def _wait_for_other_save(self, revision: int) -> TokenSnapshot[Tokens]:
        """Another process can have used the refresh token first, and not have saved its new tokens yet."""
        deadline = time.monotonic() + _OTHER_SAVE_SECONDS
        while True:
            current = await self._store.load_snapshot()
            if current.revision != revision or time.monotonic() >= deadline:
                return current
            await asyncio.sleep(0.1)

    def _require_unexpired(self, snapshot: TokenSnapshot[Tokens]) -> Tokens:
        tokens = self._require_tokens(snapshot)
        if self._is_expiring_soon(tokens):
            raise self._errors('credentials changed during refresh')
        return tokens

    def _is_expiring_soon(self, tokens: Tokens) -> bool:
        return tokens.is_expiring_soon(self._refresh_window_seconds)

    def _is_held_back(self, tokens: Tokens) -> bool:
        if self._held_back is None or tokens.is_expiring_soon(0):
            return False
        held_tokens, retry_at = self._held_back
        return held_tokens == tokens and time.monotonic() < retry_at

    def _require_tokens(self, snapshot: TokenSnapshot[Tokens]) -> Tokens:
        if snapshot.tokens is None:
            raise self._errors('subscription authentication is required')
        return snapshot.tokens
