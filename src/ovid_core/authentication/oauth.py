import asyncio
from typing import Any

import httpx2

from ovid_core.authentication.models import (
    AuthenticationInteraction,
    CompletedAuthenticationInteraction,
    FailedAuthenticationInteraction,
)
from ovid_core.errors import AuthenticationError, ClaudeLoginRejectedError
from ovid_core.oauth.callback import parse_redirect_url
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.login import OAuthLogin


class LoginSession[Login: OAuthLogin[Any]]:
    """The common part of the sign-in sessions: one login, and the task that waits for its end."""

    def __init__(self) -> None:
        self._active: tuple[Login, asyncio.Task[None]] | None = None

    async def poll(self) -> AuthenticationInteraction | None:
        return None if self._active is None else get_task_interaction(self._active[1])

    async def cancel(self) -> None:
        if self._active is None:
            return

        login, task = self._active
        await login.cancel()
        try:
            await task
        except AuthenticationError:
            return

    def _wait_for(self, login: Login) -> None:
        self._active = login, asyncio.create_task(login.wait())


def get_task_interaction(task: asyncio.Task[None] | None) -> AuthenticationInteraction | None:
    return None if task is None or not task.done() else get_finished_interaction(task)


def get_finished_interaction(task: asyncio.Task[None]) -> AuthenticationInteraction:
    if task.cancelled():
        return FailedAuthenticationInteraction(reason='cancelled')
    error = task.exception()
    if isinstance(error, ClaudeLoginRejectedError):
        return FailedAuthenticationInteraction(reason='rejected')
    if error is not None:
        return FailedAuthenticationInteraction(reason='provider_error')
    return CompletedAuthenticationInteraction()


async def deliver_callback(
    *,
    http_client: httpx2.AsyncClient,
    callback_url: str,
    redirect_uri: str,
    errors: OAuthErrors,
) -> httpx2.Response:
    parse_redirect_url(callback_url, redirect_uri=redirect_uri, errors=errors)

    return await http_client.get(callback_url)
