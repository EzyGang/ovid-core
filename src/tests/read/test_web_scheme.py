import httpx2
import pytest
from pydantic_ai._ssrf import DownloadTooLargeError
from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool, WebFetchResult
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryContent
from pytest_mock import MockerFixture

from ovid_core.capabilities import ProviderCapability, WebFetchCapabilityConfig
from ovid_core.errors import ToolApprovalRequired
from ovid_core.read import ReadArguments, ResourceReadTier
from tests.support.resource_consumer import FakePages, HandlerCapability, read_context, read_tool


URL = 'https://reader:secret@docs.example.test:8443/guide?token=abc#part'
SHOWN = '`https://docs.example.test:8443/guide`'
REQUEST = httpx2.Request('GET', URL)


def _build_web_capability(read_tier: ResourceReadTier = 'automatic') -> ProviderCapability[None]:
    return ProviderCapability[None](
        id='web_fetch', config=WebFetchCapabilityConfig(strategy='local', read_tier=read_tier)
    )


def _build_status_error(code: int) -> httpx2.HTTPStatusError:
    response = httpx2.Response(code, request=REQUEST, headers={'set-cookie': 'session=hidden'})
    return httpx2.HTTPStatusError(f'Client error {code}', request=REQUEST, response=response)


def _build_timeout_error() -> httpx2.RequestError:
    error = httpx2.RequestError('read failed')
    error.__cause__ = httpx2.ReadTimeout('timed out')
    return error


async def test_web_text_is_paged_markdown_and_a_port_stays_in_the_fetched_url(mocker: MockerFixture) -> None:
    pages = (
        WebFetchResult(url='https://host.test:8080/x', title='Guide', content='one\ntwo\nthree'),
        WebFetchResult(url='https://host.test/data', title='', content='```json\n{"a": 1}\n```'),
    )
    fetch = mocker.patch.object(WebFetchLocalTool, '__call__', autospec=True, side_effect=pages)
    tool = await read_tool(_build_web_capability())

    page = await tool.execute(read_context(), ReadArguments(path='https://host.test:8080/x', limit=3))
    data = await tool.execute(read_context(), ReadArguments(path='https://host.test/data'))

    assert [call.args[1] for call in fetch.call_args_list] == ['https://host.test:8080/x', 'https://host.test/data']
    assert page.content == (
        'URL: https://host.test:8080/x\nContent type: text/markdown\nWindow: from 1 of 5\n\nTitle: Guide\n\none\n\n'
        "Read the next window with read(path='https://host.test:8080/x', offset=4, limit=3)."
    )
    assert (page.metadata['scheme'], page.metadata['immutable']) == ('https', True)
    assert data.content == 'URL: https://host.test/data\nContent type: application/json\nWindow: from 1 of 3\n\n' + (
        '```json\n{"a": 1}\n```'
    )


async def test_binary_responses_go_to_the_format_handler_of_their_media_type(mocker: MockerFixture) -> None:
    pdf = BinaryContent(data=b'%PDF-one\ftwo', media_type='application/pdf')
    mocker.patch.object(WebFetchLocalTool, '__call__', autospec=True, return_value=pdf)
    pages = FakePages()
    with_format = await read_tool(_build_web_capability(), HandlerCapability(formats=(pages,)))
    without_format = await read_tool(_build_web_capability())

    rendered = await with_format.execute(read_context(), ReadArguments(path='https://host.test/report'))
    unsupported = await without_format.execute(read_context(), ReadArguments(path='https://host.test/report'))

    assert (
        rendered.content == 'URL: https://host.test/report\nContent type: text/plain\nWindow: from 1 of 2\n\none\ntwo'
    )
    assert [source.media_type for source in pages.calls] == ['application/pdf']
    assert unsupported.content == (
        'Cannot read `https://host.test/report` (unsupported): No format handler reads `application/pdf`'
    )


@pytest.mark.parametrize(
    ('cause', 'kind', 'message'),
    [
        (_build_status_error(404), 'not_found', f'The server answered {SHOWN} with the HTTP status 404'),
        (_build_status_error(410), 'not_found', f'The server answered {SHOWN} with the HTTP status 410'),
        (_build_status_error(500), 'unsupported', f'The server answered {SHOWN} with the HTTP status 500'),
        (_build_timeout_error(), 'unsupported', f'The request for {SHOWN} did not complete in time'),
        (httpx2.ConnectError('refused'), 'unsupported', f'The request for {SHOWN} failed'),
        (
            DownloadTooLargeError('over 52428800 bytes'),
            'too_large',
            f'The response of {SHOWN} is larger than the download limit',
        ),
        (
            ValueError('Access to private/internal IP address (10.0.0.8) is blocked.'),
            'denied',
            f'The web fetch policy blocks {SHOWN}',
        ),
        (
            ValueError('Too many redirects (11). Maximum allowed: 10'),
            'unsupported',
            f'The web fetch cannot read or convert {SHOWN}',
        ),
        (None, 'unsupported', f'The web fetch cannot read or convert {SHOWN}'),
    ],
)
async def test_fetch_failures_are_diagnostic_text_without_url_secrets_or_headers(
    mocker: MockerFixture,
    cause: Exception | None,
    kind: str,
    message: str,
) -> None:
    async def fail(fetch: WebFetchLocalTool, url: str) -> WebFetchResult:
        del fetch
        raise ModelRetry(f'Failed to fetch {url}: {cause}') from cause

    mocker.patch.object(WebFetchLocalTool, '__call__', autospec=True, side_effect=fail)
    tool = await read_tool(_build_web_capability())

    result = await tool.execute(read_context(), ReadArguments(path=URL))

    assert result.content == f'Cannot read `{URL}` ({kind}): {message}'
    assert result.metadata == {'url': URL, 'error': kind}


async def test_web_reads_ask_for_approval_by_default(mocker: MockerFixture) -> None:
    fetch = mocker.patch.object(WebFetchLocalTool, '__call__', autospec=True)
    tool = await read_tool(_build_web_capability('ask'))

    with pytest.raises(ToolApprovalRequired) as raised:
        await tool.execute(read_context(), ReadArguments(path='http://host.test/'))

    assert raised.value.metadata == {'scheme': 'http', 'url': 'http://host.test/'}
    assert fetch.call_count == 0
