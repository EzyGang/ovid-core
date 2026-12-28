from datetime import UTC, datetime
from functools import partial

from pydantic import Field, NonNegativeInt

from ovid_core.child_runs import BackgroundChildError, BackgroundChildRuns, BackgroundChildState
from ovid_core.models import BaseModel
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.commands import CancelArguments, ConversationArguments, build_command_handler, register_command
from ovid_core.server.contracts import CommandRegistration
from ovid_core.usage.models import Usage


class TaskAnswerArguments(ConversationArguments):
    id: ConversationId
    approved: bool


class TaskItem(BaseModel):
    id: ConversationId
    profile: str = Field(min_length=1)
    title: str | None
    prompt: str
    state: BackgroundChildState
    usage: Usage
    tool_calls: NonNegativeInt
    last_tool: str | None
    elapsed_seconds: NonNegativeInt
    output: str | None


class TaskList(BaseModel):
    tasks: tuple[TaskItem, ...]


class CancelledTasks(BaseModel):
    cancelled: NonNegativeInt


class AnsweredTask(BaseModel):
    id: ConversationId
    approved: bool


def build_task_commands(
    background: BackgroundChildRuns | None, redactor: SecretRedactor
) -> tuple[CommandRegistration, ...]:
    """Build the commands for the background child runs of a conversation.

    A server without background child runs passes `None`, so its client can send the same commands.
    """
    return (
        register_command(
            command_id='tasks-list',
            description='Background tasks of a conversation',
            handler=build_command_handler(ConversationArguments, partial(_list_tasks, background, redactor)),
            concurrent=True,
        ),
        register_command(
            command_id='task-cancel',
            description='Cancel one background task or every background task of a conversation',
            handler=build_command_handler(CancelArguments[ConversationId], partial(_cancel_tasks, background)),
            concurrent=True,
        ),
        register_command(
            command_id='task-answer',
            description='Approve or deny the pending calls of a waiting background task',
            handler=build_command_handler(TaskAnswerArguments, partial(_answer_task, background)),
            concurrent=True,
        ),
    )


async def _list_tasks(
    background: BackgroundChildRuns | None, redactor: SecretRedactor, arguments: ConversationArguments
) -> TaskList:
    """The records of an earlier process come from the journal, which keeps the exact text."""
    if background is None:
        return TaskList(tasks=())
    parent = arguments.conversation_id
    tasks: list[TaskItem] = []
    for record in await background.list_records(parent):
        # An active task has no result, and a wait for it lets an active run start a task that this list does not name.
        active = record.state in ('running', 'deferred')
        result = None if active else await background.collect(parent, record.child_conversation_id)
        started = record.started_at
        # A record that an earlier process started has no start time.
        elapsed = 0 if started is None else ((record.ended_at or datetime.now(UTC)) - started).total_seconds()
        tasks.append(
            TaskItem(
                id=record.child_conversation_id,
                profile=record.profile,
                title=None if record.title is None else redactor.redact(record.title),
                prompt=redactor.redact_cut(record.prompt, end=True),
                state=record.state,
                usage=record.usage,
                tool_calls=record.tool_calls,
                last_tool=record.last_tool,
                elapsed_seconds=int(elapsed),
                output=None if result is None else redactor.redact(result.content),
            )
        )
    return TaskList(tasks=tuple(tasks))


async def _cancel_tasks(
    background: BackgroundChildRuns | None, arguments: CancelArguments[ConversationId]
) -> CancelledTasks:
    if background is None:
        return CancelledTasks(cancelled=0)
    if arguments.id is None:
        return CancelledTasks(cancelled=await background.cancel_all(arguments.conversation_id))
    return CancelledTasks(cancelled=int(await background.cancel(arguments.conversation_id, arguments.id)))


async def _answer_task(background: BackgroundChildRuns | None, arguments: TaskAnswerArguments) -> AnsweredTask:
    if background is None:
        raise BackgroundChildError(f'Background task {arguments.id} does not wait for an answer')
    background.answer(arguments.conversation_id, arguments.id, approved=arguments.approved)
    return AnsweredTask(id=arguments.id, approved=arguments.approved)
