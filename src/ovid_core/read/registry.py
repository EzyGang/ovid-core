import re
from collections import Counter
from collections.abc import Mapping, Sequence

from ovid_core.errors import AgentConstructionError
from ovid_core.read.handlers import FileSchemeHandler, FormatHandler, SchemeHandler


_SCHEME = re.compile(r'[a-z][a-z0-9+.-]+')
_MEDIA_TYPE = re.compile(r'[a-z0-9][a-z0-9.+-]*/[a-z0-9][a-z0-9.+-]*')
_EXTENSION = re.compile(r'\.[a-z0-9]+')


def index_resource_schemes(handlers: Sequence[SchemeHandler], prefer: Mapping[str, str]) -> dict[str, SchemeHandler]:
    """Select one handler for each scheme, and reject a handler that cannot serve its scheme."""
    _require_unique_ids(handlers)
    claims: dict[str, list[SchemeHandler]] = {}
    for handler in handlers:
        if _SCHEME.fullmatch(handler.scheme) is None:
            raise AgentConstructionError(
                f'Resource scheme handler {handler.id!r} has the invalid scheme {handler.scheme!r}'
            )
        if handler.spec.backing == 'file' and not isinstance(handler, FileSchemeHandler):
            raise AgentConstructionError(
                f'File-backed resource scheme handler {handler.id!r} has no open_source method'
            )
        claims.setdefault(handler.scheme, []).append(handler)

    return _select_handlers(claims, prefer)


def index_resource_formats(handlers: Sequence[FormatHandler], prefer: Mapping[str, str]) -> dict[str, FormatHandler]:
    """Select one handler for each media type and each extension."""
    _require_unique_ids(handlers)
    claims: dict[str, list[FormatHandler]] = {}
    for handler in handlers:
        keys = (
            *((media_type, _MEDIA_TYPE) for media_type in handler.media_types),
            *((extension, _EXTENSION) for extension in handler.extensions),
        )
        for key, pattern in keys:
            if pattern.fullmatch(key) is None:
                raise AgentConstructionError(f'Content format handler {handler.id!r} has the invalid key {key!r}')
            claims.setdefault(key, []).append(handler)

    return _select_handlers(claims, prefer)


def _require_unique_ids(handlers: Sequence[SchemeHandler] | Sequence[FormatHandler]) -> None:
    duplicates = [identifier for identifier, count in Counter(handler.id for handler in handlers).items() if count > 1]
    if duplicates:
        raise AgentConstructionError(f'Resource handler ID {duplicates[0]!r} is registered more than once')


def _select_handlers[Handler: SchemeHandler | FormatHandler](
    claims: dict[str, list[Handler]],
    prefer: Mapping[str, str],
) -> dict[str, Handler]:
    selected: dict[str, Handler] = {}
    for key, handlers in claims.items():
        preferred = [handler for handler in handlers if len(handlers) == 1 or handler.id == prefer.get(key)]
        if not preferred:
            names = ', '.join(repr(handler.id) for handler in handlers)
            message = f'Resource handlers {names} all claim {key!r}. Name one handler ID in resource_prefer.'
            raise AgentConstructionError(message)
        selected[key] = preferred[0]

    return selected
