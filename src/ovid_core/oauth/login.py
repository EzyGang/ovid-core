from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

from ovid_core.errors import AuthenticationError
from ovid_core.models import BaseModel
from ovid_core.oauth.callback import CodeSubmissions, LoopbackCallbackServer
from ovid_core.oauth.pkce import PkceSecrets


if TYPE_CHECKING:
    from ovid_core.oauth.service import OAuthService


class OAuthLogin(ABC):
    def __init__(self, *, auth: OAuthService[Any, Any], expected_revision: int) -> None:
        self._auth = auth
        self._expected_revision = expected_revision
        self._wait_task: asyncio.Task[None] | None = None
        self._cancelled = False
        self._finished = False

    async def cancel(self) -> None:
        if self._finished:
            return

        self._cancelled = True
        task = self._wait_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError, AuthenticationError:
                pass
        await self._finish()

    def _begin_wait(self) -> None:
        if self._finished or self._wait_task is not None:
            raise self._auth._errors('login is not pending')

        self._wait_task = cast(asyncio.Task[None], asyncio.current_task())

    @abstractmethod
    async def _finish(self) -> None: ...


class CodeLogin[Tokens: BaseModel](OAuthLogin):
    """Wait for one authorization code, exchange it for tokens and save them."""

    def __init__(
        self,
        *,
        auth: OAuthService[Tokens, Any],
        source: CodeSubmissions,
        redirect_uri: str,
        pkce: PkceSecrets,
        name: str,
        expected_revision: int,
    ) -> None:
        super().__init__(auth=auth, expected_revision=expected_revision)
        self._source = source
        self._name = name
        self._pkce = pkce
        self.redirect_uri = redirect_uri

    async def wait(self) -> None:
        self._begin_wait()
        submission = None
        try:
            async with asyncio.timeout(self._auth._config.login_timeout_seconds):
                submission = await self._source.wait_for_submission()
                tokens = await self._auth._exchange_code(
                    code=submission.code, redirect_uri=self.redirect_uri, pkce=self._pkce
                )
                await self._auth._save(tokens, self)
            submission.finish(success=True)
        except TimeoutError:
            if submission is not None:
                submission.finish(success=False)
            raise self._auth._errors(f'{self._name} timed out') from None
        except asyncio.CancelledError:
            if self._cancelled:
                raise self._auth._errors('login was cancelled') from None
            raise
        except Exception:
            if submission is not None:
                submission.finish(success=False)
            raise
        finally:
            await self._finish()

    async def _finish(self) -> None:
        if self._finished:
            return

        self._finished = True
        try:
            await self._source.close()
        finally:
            await self._auth._release()


class BrowserLogin[Tokens: BaseModel](CodeLogin[Tokens]):
    """Receive the authorization code through a local callback server."""

    def __init__(
        self, *, auth: OAuthService[Tokens, Any], callback: LoopbackCallbackServer, expected_revision: int
    ) -> None:
        super().__init__(
            auth=auth,
            source=callback,
            redirect_uri=callback.redirect_uri,
            pkce=callback.pkce,
            name='browser login',
            expected_revision=expected_revision,
        )
        self._callback = callback

    @property
    def authorization_url(self) -> str:
        return self._callback.authorization_url
