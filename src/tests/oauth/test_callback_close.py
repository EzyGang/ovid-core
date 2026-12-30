import asyncio
import socket
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest

from ovid_core.codex import CodexAuth, CodexOAuthConfig
from ovid_core.errors import CodexAuthError
from ovid_core.oauth.callback import LoopbackCallbackServer
from ovid_core.oauth.errors import OAuthErrors
from tests.support.helpers import send_callback


_ERRORS = OAuthErrors(label='Test', error_type=CodexAuthError, rejected_type=CodexAuthError)


async def test_cancel_during_the_token_exchange_answers_the_browser_and_frees_the_next_login() -> None:
    exchanging = asyncio.Event()

    async def exchange(_: httpx2.Request) -> httpx2.Response:
        exchanging.set()
        await asyncio.Event().wait()
        raise AssertionError('The cancelled exchange resumed')

    async with (
        httpx2.AsyncClient(transport=httpx2.MockTransport(exchange)) as client,
        CodexAuth.create_ephemeral(http_client=client, config=CodexOAuthConfig(callback_ports=(0,))) as auth,
    ):
        login = await auth.start_browser_login()
        waiting = asyncio.create_task(login.wait())
        state = parse_qs(urlsplit(login.authorization_url).query)['state'][0]
        browser = asyncio.create_task(send_callback(login.redirect_uri, code='code', state=state))
        await exchanging.wait()

        async with asyncio.timeout(2):
            await login.cancel()
            response = await browser
            with pytest.raises(CodexAuthError, match='cancelled'):
                await waiting
            await (await auth.start_browser_login()).cancel()

    assert response.status_code == 503


@pytest.mark.parametrize('request_start', [b'', b'GET /callback?code=code&state=state HTTP/1.1\r\nHost: localhost\r\n'])
@pytest.mark.parametrize('loop_steps', [0, 3, 5])
async def test_close_does_not_wait_for_a_browser_that_sends_no_complete_request(
    request_start: bytes, loop_steps: int
) -> None:
    callback = await LoopbackCallbackServer.start(ports=(0,), callback_path='/callback', errors=_ERRORS)
    callback.expect_state('state')
    with socket.create_connection(('127.0.0.1', urlsplit(callback.redirect_uri).port or 0)) as browser:
        browser.sendall(request_start)
        for _ in range(loop_steps):
            await asyncio.sleep(0)

        async with asyncio.timeout(2):
            await callback.close()


async def test_a_redirect_after_the_close_gets_the_cancelled_answer() -> None:
    callback = await LoopbackCallbackServer.start(ports=(0,), callback_path='/callback', errors=_ERRORS)
    callback.expect_state('state')
    await callback.close()

    async with asyncio.timeout(2):
        status, _ = await callback.submit_redirect_url(f'{callback.redirect_uri}?code=code&state=state')

    assert status == 503


async def test_a_submission_whose_sender_stopped_can_still_finish() -> None:
    callback = await LoopbackCallbackServer.start(ports=(0,), callback_path='/callback', errors=_ERRORS)
    sender = asyncio.create_task(callback.submit('code'))
    submission = await callback.wait_for_submission()
    sender.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sender

    submission.finish(success=True)
    await callback.close()
