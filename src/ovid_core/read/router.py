import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from ovid_core.read.errors import ResourceReadError
from ovid_core.read.handlers import FileSchemeHandler, FormatHandler, SchemeHandler
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSource
from ovid_core.read.registry import resource_formats, resource_schemes
from ovid_core.read.window import bounded
from ovid_core.runtime.context import RunContext
from ovid_core.tools.base import ToolExecutionContext


if TYPE_CHECKING:
    from ovid_core.capabilities.base import BaseCapability


_URL = re.compile(r'([a-z][a-z0-9+.-]+)://(.*)', re.IGNORECASE | re.DOTALL)
_LINES = re.compile(r'(.+):([1-9][0-9]*)(?:([-+])([1-9][0-9]*))?', re.DOTALL)
_SNIFF_LIMIT = 8192


@dataclass(frozen=True, slots=True)
class ResourceTarget:
    """Name the handler and the window of one read.

    `path` is the requested path or URL without its line selector. `url` is the value that the handler receives.
    """

    path: str
    scheme: str
    url: str
    handler: SchemeHandler
    request: ResourceRequest


class ResourceRouter:
    """Send each read to the scheme handler of its URL, and send bytes to the format handler of their type.

    The router takes the handlers of the app and of the capabilities. A handler of a capability serves reads only while
    that capability is active, so a deferred capability must load first. `prefer` maps a scheme, a media type, or an
    extension to the handler ID that serves it when two handlers claim it. For content detection, the key is the IDs of
    the matching format handlers, sorted and joined with `|`.
    """

    def __init__(
        self,
        *,
        schemes: Sequence[SchemeHandler] = (),
        formats: Sequence[FormatHandler] = (),
        capabilities: Sequence[BaseCapability[Any]] = (),
        prefer: Mapping[str, str] = MappingProxyType({}),
    ) -> None:
        self._schemes = resource_schemes(
            (*schemes, *(handler for item in capabilities for handler in item.contributions.resource_schemes)), prefer
        )
        self._formats = resource_formats(
            (*formats, *(handler for item in capabilities for handler in item.contributions.content_formats)), prefer
        )
        self._owners = {
            id(handler): capability.id
            for capability in capabilities
            for handler in (*capability.contributions.resource_schemes, *capability.contributions.content_formats)
        }
        unique = {handler.id: handler for handler in self._formats.values() if handler.sniff_bytes > 0}
        self._sniffers = tuple(handler for _, handler in sorted(unique.items()))
        self._prefer = prefer

    def target(self, path: str, request: ResourceRequest, run: RunContext[Any]) -> ResourceTarget:
        match = _URL.fullmatch(path)
        scheme = 'file' if match is None else match.group(1).lower()
        handler = self._schemes.get(scheme)
        if handler is None and scheme == 'file':
            raise ResourceReadError(
                'unsupported', 'Local file reads need a file handler, for example `ovid_native.files`'
            )
        if handler is None:
            raise ResourceReadError('unsupported', f'No handler reads the `{scheme}` scheme')
        if not self._active(handler, run):
            message = f'The `{scheme}` scheme needs the capability `{self._owners[id(handler)]}`. Load it first.'
            raise ResourceReadError('unsupported', message)

        if handler.spec.selectors == 'lines':
            path, request = _peeled(path, request)
        url = path.split('://', 1)[1] if scheme == 'file' and match is not None else path

        return ResourceTarget(path=path, scheme=scheme, url=url, handler=handler, request=request)

    async def read(
        self, target: ResourceTarget, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        resource = None
        if target.handler.spec.backing == 'file':
            resource = await self._local(cast(FileSchemeHandler, target.handler), target, limits, context)
        if resource is None:
            resource = await self._resolved(target, limits, context)

        return bounded(resource, target.request, limits)

    def instructions(self, run: RunContext[Any]) -> str | None:
        schemes = [
            f'- `{handler.scheme}://`: {doc}'
            for handler in self._schemes.values()
            if self._active(handler, run) and (doc := handler.prompt_doc()) is not None
        ]
        formats = {handler.id: handler for handler in self._formats.values() if self._active(handler, run)}
        lines: list[str] = []
        if schemes:
            lines.extend(('The `read` tool reads local paths and these resource URLs:', *schemes))
        if formats:
            lines.append('The `read` tool renders these content formats:')
            lines.extend(
                f'- `{item.id}`: {", ".join((*item.media_types, *item.extensions))}' for item in formats.values()
            )

        return '\n'.join(lines) if lines else None

    async def _local(
        self,
        handler: FileSchemeHandler,
        target: ResourceTarget,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource | None:
        run = context.run
        format = self._format(PurePosixPath(target.url).suffix.lower(), run)
        sniffers = self._active_sniffers(run) if format is None else ()
        if format is None and not sniffers:
            return None

        source = await handler.open_source(target.url, limits, context)
        format = format or await self._matched(sniffers, source, target.url)
        if format is None:
            return None

        return await _rendered(format, source, target.request, limits, context)

    async def _resolved(
        self,
        target: ResourceTarget,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource:
        resource = await target.handler.resolve(target.url, target.request, limits, context)
        if resource.data is None:
            immutable = target.handler.spec.immutable if resource.immutable is None else resource.immutable
            return resource.model_copy(update={'immutable': immutable})

        media_type = resource.content_type.split(';', 1)[0].strip().lower()
        run = context.run
        source = ResourceSource(name=target.url, size=len(resource.data), data=resource.data, media_type=media_type)
        format = (
            self._format(media_type, run)
            or self._format(PurePosixPath(target.url).suffix.lower(), run)
            or await self._matched(self._active_sniffers(run), source, target.url)
        )
        if format is None:
            raise ResourceReadError('unsupported', f'No format handler reads `{media_type}`')

        return await _rendered(format, source, target.request, limits, context)

    def _active_sniffers(self, run: RunContext[Any]) -> tuple[FormatHandler, ...]:
        return tuple(handler for handler in self._sniffers if self._active(handler, run))

    async def _matched(
        self, sniffers: tuple[FormatHandler, ...], source: ResourceSource, url: str
    ) -> FormatHandler | None:
        """Return the one sniffing format handler that matches the head of the source, in handler ID order."""
        if not sniffers:
            return None

        head = await source.head(min(max(handler.sniff_bytes for handler in sniffers), _SNIFF_LIMIT))
        matched = [handler for handler in sniffers if handler.matches(head)]
        if len(matched) < 2:
            return next(iter(matched), None)

        key = '|'.join(handler.id for handler in matched)
        preferred = next((handler for handler in matched if handler.id == self._prefer.get(key)), None)
        if preferred is None:
            names = ', '.join(f'`{handler.id}`' for handler in matched)
            message = f'The format handlers {names} all match `{url}`. Name one handler ID in resource_prefer[{key!r}].'
            raise ResourceReadError('unsupported', message)

        return preferred

    def _format(self, key: str, run: RunContext[Any]) -> FormatHandler | None:
        handler = self._formats.get(key)
        if handler is None or not self._active(handler, run):
            return None

        return handler

    def _active(self, handler: SchemeHandler | FormatHandler, run: RunContext[Any]) -> bool:
        owner = self._owners.get(id(handler))
        return owner is None or owner not in run.inactive_capabilities


async def _rendered(
    format: FormatHandler,
    source: ResourceSource,
    request: ResourceRequest,
    limits: ResourceLimits,
    context: ToolExecutionContext[Any],
) -> Resource:
    if source.size > limits.input_bytes:
        message = f'The source has {source.size} bytes, over the input limit of {limits.input_bytes} bytes'
        raise ResourceReadError('too_large', message)
    if request.operation is not None and request.operation not in format.operations:
        raise ResourceReadError('unsupported', f'The `{format.id}` format has no operation `{request.operation}`')

    resource = await format.render(source, request, limits, context)
    return resource.model_copy(update={'immutable': True})


def _peeled(path: str, request: ResourceRequest) -> tuple[str, ResourceRequest]:
    match = _LINES.fullmatch(path)
    if match is None:
        return path, request

    base, start, operator, end = match.groups()
    first = int(start)
    limit = 1
    if operator == '+':
        limit = int(end)
    elif operator == '-' and int(end) < first:
        raise ResourceReadError('unsupported', f'The line selector of `{path}` ends before it starts')
    elif operator == '-':
        limit = int(end) - first + 1

    return base, request.model_copy(update={'offset': request.offset or first, 'limit': request.limit or limit})
