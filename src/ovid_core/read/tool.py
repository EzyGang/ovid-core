from pydantic import Field, JsonValue, NonNegativeInt, PositiveInt

from ovid_core.errors import ToolApprovalRequired, ToolExecutionError
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.handlers import AccessDescriber
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest
from ovid_core.read.router import ResourceRouter, ResourceTarget
from ovid_core.tools.access import CallAccess, ResourceAccess
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolEffect, ToolResult


READ_DESCRIPTION = (
    'Read a local path or a resource URL. '
    'The instructions list the URL schemes and content formats that this agent can read. '
    'To select lines of a local text file, add `:N-M` to the path. '
    'To select pages, rows, or a window of a resource URL, use `offset` and `limit`. '
    'When the result names a continuation, use it in the next `read` call.'
)


class ReadArguments(BaseModel):
    path: str = Field(
        min_length=1,
        description='A local path or a resource URL. '
        'The suffix `:N-M`, `:N`, or `:N+K` selects lines of a local text file.',
    )
    offset: PositiveInt | None = Field(
        default=None, description='The first page or row, or the first line of a resource URL, counted from 1.'
    )
    limit: PositiveInt | None = Field(
        default=None, description='The number of pages or rows, or the number of lines of a resource URL.'
    )
    sheet: str | None = Field(default=None, description='The sheet of a spreadsheet.')
    operation: str | None = Field(default=None, description='An operation of the content format handler.')


class ReadScriptResult(BaseModel):
    path: str = Field(description='The path or URL without its line selector.')
    text: str
    offset: PositiveInt | None = Field(description='The first line, page, or row of `text`, counted from 1.')
    total: NonNegativeInt | None = Field(description='The number of lines, pages, or rows, when known.')
    truncated: bool = Field(description='Whether a read limit cut `text`.')
    tag: str | None = Field(description='The version tag of a text file, for the tools that edit it.')


class ReadTool[Deps](BaseTool[Deps, ReadArguments, ToolResult]):
    id = 'read'
    description = READ_DESCRIPTION
    args_type = ReadArguments
    result_type = ToolResult
    effect = ToolEffect(kind='read', replay='safe')
    script_result_type = ReadScriptResult

    def __init__(self, router: ResourceRouter, limits: ResourceLimits) -> None:
        self._router = router
        self._limits = limits

    async def describe_access(self, context: ToolExecutionContext[Deps], arguments: ReadArguments) -> CallAccess:
        try:
            target = self._router.resolve_target(arguments.path, ResourceRequest(), context.run)
        except ResourceReadError:
            # The call returns this error and reads nothing.
            return CallAccess(complete=True)

        handler = target.handler
        if isinstance(handler, AccessDescriber):
            return handler.describe_access(target.url)
        if handler.spec.backing == 'file':
            return CallAccess()
        resource = ResourceAccess(scheme=target.scheme, url=arguments.path, asks=handler.spec.read_tier == 'ask')
        return CallAccess(complete=True, resources=(resource,))

    async def execute(self, context: ToolExecutionContext[Deps], arguments: ReadArguments) -> ToolResult:
        request = ResourceRequest(
            offset=arguments.offset, limit=arguments.limit, sheet=arguments.sheet, operation=arguments.operation
        )
        try:
            target = self._router.resolve_target(arguments.path, request, context.run)
            if target.handler.spec.read_tier == 'ask' and not context.approved:
                raise ToolApprovalRequired({'scheme': target.scheme, 'url': arguments.path})
            resource = await self._router.read(target, self._limits, context)
        except ResourceReadError as error:
            message = f'Cannot read `{arguments.path}` ({error.kind}): {error}'
            if context.script_call:
                raise ToolExecutionError(message) from error
            return ToolResult(content=message, metadata={'url': arguments.path, 'error': error.kind})

        if context.script_call and (resource.files or resource.dropped_files):
            raise ToolExecutionError(
                f'`{target.path}` is {resource.content_type} content, and a script gets only text. '
                'Call `read` directly to see it.'
            )
        if context.script_call:
            script_result = ReadScriptResult(
                path=target.path,
                text=resource.text,
                offset=resource.offset,
                total=resource.total,
                truncated=resource.truncated,
                tag=resource.tag,
            )
            return ToolResult(content=script_result.model_dump(mode='json'))

        return ToolResult(
            content=self._format_text(target, resource),
            metadata=_build_metadata(target, resource),
            files=resource.files,
        )

    def _format_text(self, target: ResourceTarget, resource: Resource) -> str:
        lines = [resource.text]
        if resource.framed:
            total = '' if resource.total is None else f' of {resource.total}'
            lines = [
                f'URL: {target.path}',
                f'Content type: {resource.content_type}',
                f'Window: from {resource.offset}{total}',
                '',
                resource.text,
            ]
            if resource.truncated:
                lines.append('A read limit cut this window.')
            if resource.over_limit:
                chars = self._limits.output_chars
                lines.append(
                    f'The handler returned more than the output limit of {chars} characters; the text was cut.'
                )
            if resource.next_offset is not None:
                limit = '' if target.request.limit is None else f', limit={target.request.limit}'
                path = target.path
                lines.append(f'Read the next window with read(path={path!r}, offset={resource.next_offset}{limit}).')
        if resource.dropped_files:
            limit = self._limits.file_bytes
            lines.append(f'Dropped {resource.dropped_files} returned files over the file limit of {limit} bytes.')

        return '\n'.join(lines)


def _build_metadata(target: ResourceTarget, resource: Resource) -> dict[str, JsonValue]:
    return {
        'url': target.path,
        'scheme': target.scheme,
        'content_type': resource.content_type,
        'immutable': resource.immutable,
        'offset': resource.offset,
        'next_offset': resource.next_offset,
        'total': resource.total,
        'truncated': resource.truncated,
        'dropped_files': resource.dropped_files,
        'resource': resource.metadata,
    }
