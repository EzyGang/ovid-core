from typing import Any, cast

from pydantic_ai.capabilities import AbstractCapability, Capability, WebFetch, WebSearch
from pydantic_ai.exceptions import UserError
from pydantic_ai.native_tools import WebFetchTool
from pydantic_ai.tools import Tool

from ovid_core.adapters.pydantic_ai.effects import ACCESS_KEY
from ovid_core.capabilities.integrations import WebFetchCapabilityConfig, WebSearchCapabilityConfig
from ovid_core.errors import AgentConstructionError


def adapt_web_search(config: WebSearchCapabilityConfig) -> WebSearch[Any]:
    try:
        search = WebSearch(
            native=config.strategy != 'local',
            local='duckduckgo' if config.strategy != 'native' else None,
            search_context_size=config.search_context_size,
            allowed_domains=convert_to_optional_list(config.allowed_domains),
            blocked_domains=convert_to_optional_list(config.blocked_domains),
            max_uses=config.max_uses,
            external_web_access=config.external_web_access,
        )
    except UserError as error:
        raise AgentConstructionError('Local web search requires the ovid-core[web-search] extra') from error

    if isinstance(search.local, Tool):
        # The tool sends its query to one search service and reads nothing else.
        search.local.metadata = {ACCESS_KEY: {'complete': True}}
    return search


def adapt_web_fetch(config: WebFetchCapabilityConfig) -> AbstractCapability[Any]:
    """Build the provider-run fetch of the `native` and `auto` strategies.

    The `local` and `auto` strategies read web pages through the `http` and `https` schemes of the `read` tool.
    Thus they add no local fetch tool. With `auto`, a model without the provider-run fetch does not get it.
    """
    if config.strategy == 'local':
        return Capability[Any]()

    fetch = WebFetch[Any](
        native=True,
        allowed_domains=convert_to_optional_list(config.allowed_domains),
        blocked_domains=convert_to_optional_list(config.blocked_domains),
        max_uses=config.max_uses,
        enable_citations=config.enable_citations,
        max_content_tokens=config.max_content_tokens,
    )
    if config.strategy == 'auto':
        cast(WebFetchTool, fetch.native).optional = True

    return fetch


def convert_to_optional_list(values: tuple[str, ...] | None) -> list[str] | None:
    return list(values) if values is not None else None
