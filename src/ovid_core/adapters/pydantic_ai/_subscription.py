import json
import re
from collections.abc import Iterable
from types import TracebackType
from typing import Any, cast

import httpx2
from pydantic import JsonValue
from pydantic_ai.models import Model
from pydantic_ai.providers import Provider

from ovid_core.models import BaseModel
from ovid_core.routing.options import ModelProviderOption, SelectionOption


_KEPT_HEADERS = frozenset({'retry-after', 'retry-after-ms', 'request-id', 'x-request-id', 'x-should-retry'})
_KEPT_HEADER_PREFIXES = ('x-ratelimit-', 'anthropic-ratelimit-unified-')
_SECRET = re.compile(r'(?i)\bbearer\s+[^\s"\',]+|\b(?:[\w-]+\.)?eyJ[\w-]+\.[\w-]+|\bsk-[\w-]+')
_MAX_TEXT = 500


class ClientClosingModel(Model):
    """Close the SDK client on exit, because a provider does not close a client that the factory passed in."""

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        try:
            return await super().__aexit__(exc_type, exc_val, exc_tb)
        finally:
            await cast(Provider[Any], self.provider).client.close()


def build_subscription_provider_option(provider: str, model_names: Iterable[str]) -> ModelProviderOption:
    return ModelProviderOption(
        value=provider,
        label=provider,
        description=f'Models available through the {provider} provider.',
        models=tuple(SelectionOption(value=name, label=name, description=f'{provider}:{name}') for name in model_names),
    )


async def read_error_response(response: httpx2.Response) -> tuple[JsonValue, dict[str, str]]:
    """Return the JSON body, or `None` for another body, and the headers that are safe to keep."""
    content = await response.aread()
    await response.aclose()
    headers = {
        key: value
        for key, value in response.headers.items()
        if key in _KEPT_HEADERS or key.startswith(_KEPT_HEADER_PREFIXES)
    }
    try:
        return json.loads(content), headers
    except ValueError:
        return None, headers


def build_json_error_response(
    body: BaseModel,
    *,
    status_code: int,
    headers: dict[str, str],
    request: httpx2.Request,
) -> httpx2.Response:
    return httpx2.Response(
        status_code=status_code,
        content=body.model_dump_json(exclude_none=True),
        headers={**headers, 'content-type': 'application/json'},
        request=request,
    )


def scrub_text(text: str) -> str:
    return _SECRET.sub('[redacted]', text)[:_MAX_TEXT]
