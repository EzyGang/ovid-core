from pydantic import Field, JsonValue, PositiveInt

from ovid_core.errors import ToolApprovalRequired
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest
from ovid_core.read.router import ResourceRouter, ResourceTarget
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolEffect, ToolResult


READ_DESCRIPTION = (
    'Read a local path or a resource URL. '
    'The instructions list the URL schemes and content formats that this agent can read. '
    'Use `offset` and `limit` to read one window of lines, pages, or rows. '
    'When the result names a next window, call `read` again with that offset.'
)


class ReadArguments(BaseModel):
    path: str = Field(
        min_length=1,
        description='A local path or a resource URL. A trailing `:N`, `:N-M`, or `:N+K` selects lines in a text file.',
    )
    offset: PositiveInt | None = Field(default=None, description='The first line, page, or row, counted from 1.')
    limit: PositiveInt | None = Field(default=None, description='The number of lines, pages, or rows.')
    sheet: str | None = Field(default=None, description='The sheet of a spreadsheet.')
    operation: str | None = Field(default=None, description='An operation of the content format handler.')


class ReadTool[Deps](BaseTool[Deps, ReadArguments, ToolResult]):
    id = 'read'
    description = READ_DESCRIPTION
    args_type = ReadArguments
    result_type = ToolResult
    effect = ToolEffect(kind='read', replay='safe')

    def __init__(self, router: ResourceRouter, limits: ResourceLimits) -> None:
        self._router = router
        self._limits = limits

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
            return ToolResult(
                content=f'Cannot read `{arguments.path}` ({error.kind}): {error}',
                metadata={'url': arguments.path, 'error': error.kind},
            )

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
