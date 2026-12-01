from typing import Any, Literal

from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.exceptions import UserError

from ovid_core.capabilities.integrations import WebFetchCapabilityConfig, WebSearchCapabilityConfig
from ovid_core.errors import AgentConstructionError


# Each strategy maps to the upstream `native` flag and to whether the local tool is used.
_STRATEGIES: dict[Literal['native', 'local', 'auto'], tuple[bool, bool]] = {
    'native': (True, False),
    'local': (False, True),
    'auto': (True, True),
}


def adapt_web_search(config: WebSearchCapabilityConfig) -> WebSearch[Any]:
    native, local = _STRATEGIES[config.strategy]
    try:
        return WebSearch(
            native=native,
            local='duckduckgo' if local else None,
            search_context_size=config.search_context_size,
            allowed_domains=optional_list(config.allowed_domains),
            blocked_domains=optional_list(config.blocked_domains),
            max_uses=config.max_uses,
            external_web_access=config.external_web_access,
        )
    except UserError as error:
        raise AgentConstructionError('Local web search requires the ovid-core[web-search] extra') from error


def adapt_web_fetch(config: WebFetchCapabilityConfig) -> WebFetch[Any]:
    native, local = _STRATEGIES[config.strategy]
    try:
        return WebFetch(
            native=native,
            local=True if local else None,
            allowed_domains=optional_list(config.allowed_domains),
            blocked_domains=optional_list(config.blocked_domains),
            max_uses=config.max_uses,
            enable_citations=config.enable_citations,
            max_content_tokens=config.max_content_tokens,
        )
    except UserError as error:
        raise AgentConstructionError('Local web fetch requires the ovid-core[web-fetch] extra') from error


def optional_list(values: tuple[str, ...] | None) -> list[str] | None:
    return list(values) if values is not None else None
