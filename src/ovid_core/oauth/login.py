from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

from ovid_core.errors import AuthenticationError
from ovid_core.oauth.callback import CodeSubmission, CodeSubmissions, LoopbackCallbackServer
from ovid_core.oauth.models import OAuthTokens
from ovid_core.oauth.pkce import PkceSecrets


if TYPE_CHECKING:
    from ovid_core.oauth.service import OAuthService


class OAuthLogin[Tokens: OAuthTokens](ABC):
    def __init__(self, *, auth: OAuthService[Tokens, Any], name: str, expected_revision: int) -> None:
        self._auth = auth
        self._name = name
        self._expected_revision = expected_revision
        self._wait_task: asyncio.Task[None] | None = None
        self._cancelled = False
        self._finished = False

    async def wait(self) -> None:
        if self._finished or self._wait_task is not None:
            raise self._auth._errors('login is not pending')

        self._wait_task = cast(asyncio.Task[None], asyncio.current_task())
        success = None
        try:
            async with asyncio.timeout(self._auth._config.login_timeout_seconds):
                tokens = await self._obtain_tokens()
                await self._auth._save(tokens, self)
            success = True
        except TimeoutError:
            success = False
            raise self._auth._errors(f'{self._name} timed out') from None
        except asyncio.CancelledError:
            if self._cancelled:
                raise self._auth._errors('login was cancelled') from None
            raise
        except Exception:
            success = False
            raise
        finally:
            await self._finish(success)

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
        await self._finish(None)

    async def _finish(self, success: bool | None) -> None:
        if self._finished:
            return

        self._finished = True
        try:
            await self._close_source(success)
        finally:
            await self._auth._release()

    @abstractmethod
    async def _obtain_tokens(self) -> Tokens: ...

    @abstractmethod
    async def _close_source(self, success: bool | None) -> None:
        """Tell the source of the code how the login ended, and close it. `None` stands for a cancelled login."""


class CodeLogin[Tokens: OAuthTokens](OAuthLogin[Tokens]):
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
        super().__init__(auth=auth, name=name, expected_revision=expected_revision)
        self._source = source
        self._pkce = pkce
        self._submission: CodeSubmission | None = None
        self.redirect_uri = redirect_uri

    async def _obtain_tokens(self) -> Tokens:
        self._submission = await self._source.wait_for_submission()
        return await self._auth._exchange_code(
            code=self._submission.code, redirect_uri=self.redirect_uri, pkce=self._pkce
        )

    async def _close_source(self, success: bool | None) -> None:
        try:
            if self._submission is not None and success is not None:
                self._submission.finish(success=success)
        finally:
            await self._source.close()


class BrowserLogin[Tokens: OAuthTokens](CodeLogin[Tokens]):
    def __init__(
        self,
        *,
        auth: OAuthService[Tokens, Any],
        callback: LoopbackCallbackServer,
        pkce: PkceSecrets,
        authorization_url: str,
        expected_revision: int,
    ) -> None:
        super().__init__(
            auth=auth,
            source=callback,
            redirect_uri=callback.redirect_uri,
            pkce=pkce,
            name='browser login',
            expected_revision=expected_revision,
        )
        self.authorization_url = authorization_url
