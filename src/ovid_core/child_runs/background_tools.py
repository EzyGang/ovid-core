from datetime import UTC, datetime

from pydantic import Field

from ovid_core.child_runs.background import BackgroundChildRuns
from ovid_core.child_runs.models import BackgroundChildRecord
from ovid_core.errors import ToolRetryError
from ovid_core.models import BaseModel
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolEffect, ToolResult


_MAX_WAIT_SECONDS = 300


class TaskStatusArgs(BaseModel):
    ids: tuple[str, ...] | None = Field(default=None, description='IDs of background tasks. Omit them for all tasks.')


class TaskIdArgs(BaseModel):
    id: str = Field(description='ID of a background task.')


class TaskCollectArgs(TaskIdArgs):
    wait_seconds: int = Field(
        default=0, ge=0, le=_MAX_WAIT_SECONDS, description='Time to wait for a running task to end.'
    )


class _BackgroundTool[Deps, Args: BaseModel](BaseTool[Deps, Args, ToolResult]):
    scriptable = False
    result_type = ToolResult

    def __init__(self, background: BackgroundChildRuns) -> None:
        self.background = background

    async def _load_records(
        self, context: ToolExecutionContext[Deps], ids: tuple[str, ...] | None
    ) -> tuple[BackgroundChildRecord, ...]:
        """Return the given background children of the parent conversation, or all of them."""
        records = await self.background.list_records(context.run.conversation_id)
        if ids is None:
            return records

        known = {str(record.child_conversation_id): record for record in records}
        unknown = [child_id for child_id in ids if child_id not in known]
        if unknown:
            raise ToolRetryError(
                f'Unknown background tasks: {", ".join(unknown)}. Use one of: {", ".join(known) or "none"}'
            )

        return tuple(known[child_id] for child_id in ids)


class TaskStatusTool[Deps](_BackgroundTool[Deps, TaskStatusArgs]):
    id = 'task_status'
    description = 'Show the state of the background tasks of this conversation.'
    args_type = TaskStatusArgs
    effect = ToolEffect(kind='read', replay='safe')

    async def execute(self, context: ToolExecutionContext[Deps], arguments: TaskStatusArgs) -> ToolResult:
        records = await self._load_records(context, arguments.ids)

        return ToolResult(content='\n'.join(format_status_line(record) for record in records) or 'No background tasks.')


class TaskCollectTool[Deps](_BackgroundTool[Deps, TaskCollectArgs]):
    id = 'task_collect'
    description = 'Return the full output of an ended background task, or its state while it runs.'
    args_type = TaskCollectArgs
    effect = ToolEffect(kind='read', replay='safe')
    # A tool has one fixed timeout, so it covers the largest wait.
    timeout_seconds = _MAX_WAIT_SECONDS + 10

    async def execute(self, context: ToolExecutionContext[Deps], arguments: TaskCollectArgs) -> ToolResult:
        [record] = await self._load_records(context, (arguments.id,))
        result = await self.background.collect(
            context.run.conversation_id, record.child_conversation_id, wait_seconds=arguments.wait_seconds
        )
        if result is not None:
            return result

        [record] = await self._load_records(context, (arguments.id,))
        return ToolResult(content=format_status_line(record))


class TaskCancelTool[Deps](_BackgroundTool[Deps, TaskIdArgs]):
    id = 'task_cancel'
    description = 'Cancel a running background task, or one that waits for an approval.'
    args_type = TaskIdArgs
    # A second cancel changes nothing.
    effect = ToolEffect(kind='external', replay='safe')

    async def execute(self, context: ToolExecutionContext[Deps], arguments: TaskIdArgs) -> ToolResult:
        [record] = await self._load_records(context, (arguments.id,))
        if await self.background.cancel(record.child_conversation_id):
            return ToolResult(content=f'Cancelled background task {record.child_conversation_id}.')

        return ToolResult(content=format_status_line(record))


def format_status_line(record: BackgroundChildRecord) -> str:
    """One line with the ID, the profile, the state, the elapsed time, the tokens, the tool calls and the last tool."""
    end = record.ended_at or datetime.now(UTC)
    elapsed = '-' if record.started_at is None else f'{(end - record.started_at).total_seconds():.0f} s'

    return (
        f'{record.child_conversation_id} {record.profile} {record.state}, {elapsed}, '
        f'{record.usage.total_tokens} tokens, {record.tool_calls} tool calls, last tool {record.last_tool or "-"}'
    )
