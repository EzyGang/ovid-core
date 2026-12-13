import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import httpx2
from pydantic_ai._ssrf import DownloadTooLargeError
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import BinaryContent

from ovid_core.adapters.pydantic_ai.web import convert_to_optional_list
from ovid_core.capabilities.integrations import WebFetchCapabilityConfig
from ovid_core.errors import AgentConstructionError
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSpec
from ovid_core.tools.base import ToolExecutionContext


if TYPE_CHECKING:
    from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool


@dataclass(frozen=True, slots=True)
class WebSchemeHandler:
    """Read one `http` or `https` URL with the local web fetch of Pydantic AI.

    The fetch refuses private, link-local, and cloud metadata addresses on each redirect, and applies the domain lists.
    Text becomes Markdown. Other bytes go to the format handler of their media type.
    """

    id: str
    scheme: str
    spec: ResourceSpec
    fetch: WebFetchLocalTool

    def get_prompt_doc(self) -> str:
        return 'reads a web page as Markdown text. A PDF or an image goes to the format handler of its media type.'

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        del request, limits, context
        try:
            result = await self.fetch(url)
        except ModelRetry as error:
            # The upstream error contains the full URL, so the read error does not keep it as its cause.
            raise _read_error(error.__cause__, url) from None

        if isinstance(result, BinaryContent):
            return Resource(data=result.data, content_type=result.media_type)

        title, content = result['title'], result['content']
        content_type = 'application/json' if not title and content.startswith('```json\n') else 'text/markdown'
        return Resource(text=f'Title: {title}\n\n{content}' if title else content, content_type=content_type)


def build_web_scheme_handlers(config: WebFetchCapabilityConfig) -> tuple[WebSchemeHandler, ...]:
    """Build the `http` and `https` handlers with one local fetch. The `read` tool pages the full text."""
    try:
        from pydantic_ai.common_tools.web_fetch import WebFetchLocalTool
    except ImportError as error:
        raise AgentConstructionError('Local web fetch requires the ovid-core[web-fetch] extra') from error

    fetch = WebFetchLocalTool(
        max_content_length=None,
        allow_local_urls=False,
        timeout=30,
        allowed_domains=convert_to_optional_list(config.allowed_domains),
        blocked_domains=convert_to_optional_list(config.blocked_domains),
    )
    spec = ResourceSpec(backing='remote', selectors='none', immutable=True, read_tier=config.read_tier)

    return tuple(
        WebSchemeHandler(id=f'web_fetch.{scheme}', scheme=scheme, spec=spec, fetch=fetch)
        for scheme in ('http', 'https')
    )


def _read_error(cause: BaseException | None, url: str) -> ResourceReadError:
    """Map the cause of a failed fetch to a read error that shows `url` without user info, query, or fragment."""
    scheme, _, rest = url.partition('://')
    authority, slash, path = re.split(r'[?#]', rest, maxsplit=1)[0].partition('/')
    shown = f'`{scheme}://{authority.rpartition("@")[2]}{slash}{path}`'
    if isinstance(cause, DownloadTooLargeError):
        return ResourceReadError('too_large', f'The response of {shown} is larger than the download limit')
    if isinstance(cause, httpx2.HTTPStatusError):
        status = cause.response.status_code
        kind = 'not_found' if status in (404, 410) else 'unsupported'
        return ResourceReadError(kind, f'The server answered {shown} with the HTTP status {status}')
    if isinstance(cause, httpx2.RequestError):
        result = 'did not complete in time' if isinstance(cause.__cause__, httpx2.TimeoutException) else 'failed'
        return ResourceReadError('unsupported', f'The request for {shown} {result}')
    if isinstance(cause, ValueError) and re.search(r'is blocked|not in the allowed domains', str(cause)):
        return ResourceReadError('denied', f'The web fetch policy blocks {shown}')

    return ResourceReadError('unsupported', f'The web fetch cannot read or convert {shown}')
