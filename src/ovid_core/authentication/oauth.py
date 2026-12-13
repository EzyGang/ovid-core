import asyncio
from urllib.parse import urlsplit

import httpx2

from ovid_core.authentication.models import (
    AuthenticationInteraction,
    CompletedAuthenticationInteraction,
    FailedAuthenticationInteraction,
)
from ovid_core.errors import AuthenticationError, ClaudeLoginRejectedError
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.login import OAuthLogin


def get_task_interaction(task: asyncio.Task[None] | None) -> AuthenticationInteraction | None:
    if task is None or not task.done():
        return None
    return get_finished_interaction(task)


def get_finished_interaction(task: asyncio.Task[None]) -> AuthenticationInteraction:
    if task.cancelled():
        return FailedAuthenticationInteraction(reason='cancelled')
    error = task.exception()
    if isinstance(error, ClaudeLoginRejectedError):
        return FailedAuthenticationInteraction(reason='rejected')
    if error is not None:
        return FailedAuthenticationInteraction(reason='provider_error')
    return CompletedAuthenticationInteraction()


async def cancel_login(login: OAuthLogin | None, task: asyncio.Task[None] | None) -> None:
    if login is not None:
        await login.cancel()
    if task is not None:
        try:
            await task
        except AuthenticationError:
            return


async def deliver_callback(
    *,
    http_client: httpx2.AsyncClient,
    callback_url: str,
    redirect_uri: str,
    errors: OAuthErrors,
) -> httpx2.Response:
    """Send a pasted callback URL to the local callback server of the pending login."""
    callback = urlsplit(callback_url)
    expected = urlsplit(redirect_uri)
    if (
        callback.scheme != expected.scheme
        or callback.netloc != expected.netloc
        or callback.path != expected.path
        or not callback.query
        or callback.fragment
    ):
        raise errors('callback URL does not match the pending login')

    return await http_client.get(callback_url)
