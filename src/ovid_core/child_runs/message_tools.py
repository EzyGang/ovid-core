from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import Field

from ovid_core.child_runs.background import BackgroundChildRuns
from ovid_core.child_runs.background_child import BackgroundChild
from ovid_core.child_runs.messages import MAIN_ADDRESS, ChildInbox, format_message
from ovid_core.child_runs.models import ChildMessageSent
from ovid_core.errors import ToolExecutionError, ToolRetryError
from ovid_core.models import BaseModel
from ovid_core.relay import (
    RelayAddress,
    RelayMessageId,
    RelayReceipt,
    RelaySendArguments,
    RelaySendResult,
    RelaySendTool,
    RelayWaitResult,
)
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.access import CallAccess
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolEffect


_MAX_WAIT_SECONDS = 600


class ParentSendTool[Deps](RelaySendTool[Deps]):
    scriptable = False

    def __init__(self, background: BackgroundChildRuns, parent_conversation_id: ConversationId) -> None:
        super().__init__(
            background.get_parent_connection(parent_conversation_id),
            description=(
                'Send a message to a running background task. Give the task ID in to. '
                'To answer a question, give its message ID in reply_to. '
                'The task gets the message with its next model request.'
            ),
        )
        self._background = background

    async def execute(self, context: ToolExecutionContext[Deps], arguments: RelaySendArguments) -> RelaySendResult:
        contacts = await self._connection.list_contacts()
        if arguments.to not in {contact.address for contact in contacts}:
            raise ToolExecutionError(
                f'Background task {arguments.to} does not run, so it did not get the message. '
                'To continue an ended task, call task with its ID as resume.'
            )

        result = await super().execute(context, arguments)
        self._background.publish_message(
            ChildMessageSent(
                child_conversation_id=ConversationId(root=UUID(str(arguments.to))),
                message_id=result.receipt.message_id,
                sender=MAIN_ADDRESS,
                recipient=arguments.to,
                text=arguments.message,
                reply_to=arguments.reply_to,
            )
        )

        return result


class ChildSendTool[Deps](RelaySendTool[Deps]):
    """The relay accepts a message before its delivery, but a full report queue can drop it. So the tool sends to the
    parent directly, and a dropped message is a tool failure."""

    scriptable = False

    def __init__(self, background: BackgroundChildRuns, child: BackgroundChild[Any]) -> None:
        super().__init__(
            child.inbox.connection,
            description=(
                'Send a message to main, the agent that started you. '
                'Ask a question only when you cannot continue without the answer, then call relay_wait. '
                'Your final output is still your report.'
            ),
        )
        self._background = background
        self._child = child

    async def execute(self, context: ToolExecutionContext[Deps], arguments: RelaySendArguments) -> RelaySendResult:
        del context
        if arguments.to != MAIN_ADDRESS:
            raise ToolRetryError(f'Unknown address {arguments.to}. The only address is {MAIN_ADDRESS}.')

        child_id = self._child.child_conversation_id
        address = RelayAddress(str(child_id))
        message_id = RelayMessageId.new()
        text = format_message(
            arguments.message,
            message_id=message_id,
            reply_to=arguments.reply_to,
            sender=f'background task {child_id} ({self._child.run.profile.name})',
            address=address,
        )
        if await self._background.send_to_parent(self._child, text) == 'dropped':
            raise ToolExecutionError(
                'Main did not get the message. Do not wait for an answer. '
                'Continue with your best judgment, and state the assumption in your report.'
            )

        self._background.publish_message(
            ChildMessageSent(
                child_conversation_id=child_id,
                message_id=message_id,
                sender=address,
                recipient=MAIN_ADDRESS,
                text=arguments.message,
                reply_to=arguments.reply_to,
            )
        )
        receipt = RelayReceipt(message_id=message_id, recipient=MAIN_ADDRESS, accepted_at=datetime.now(UTC))
        return RelaySendResult(content=receipt.model_dump(mode='json'), receipt=receipt)


class ChildWaitArguments(BaseModel):
    timeout_seconds: float = Field(default=_MAX_WAIT_SECONDS, ge=0, le=_MAX_WAIT_SECONDS)


class ChildWaitTool[Deps](BaseTool[Deps, ChildWaitArguments, RelayWaitResult]):
    """It has no filter, because a parent can answer without `reply_to`, and a filtered wait would not end."""

    id = 'relay_wait'
    description = 'Wait for the next message from main. Other messages from main arrive by themselves, so do not poll.'
    args_type = ChildWaitArguments
    result_type = RelayWaitResult
    effect = ToolEffect(kind='external', replay='unsafe')
    access = CallAccess(complete=True)
    timeout_seconds = _MAX_WAIT_SECONDS + 10
    scriptable = False

    def __init__(self, inbox: ChildInbox) -> None:
        self._inbox = inbox

    async def execute(self, context: ToolExecutionContext[Deps], arguments: ChildWaitArguments) -> RelayWaitResult:
        del context
        if self._inbox.has_steered_messages:
            return RelayWaitResult(content='A message from main arrived. It follows this result.', message=None)

        message = await self._inbox.connection.wait(timeout_seconds=arguments.timeout_seconds)
        if message is None:
            return RelayWaitResult(
                content=(
                    'No message arrived. Continue with your best judgment, and state the assumption in your report.'
                ),
                message=None,
            )

        return RelayWaitResult(content=message.model_dump(mode='json'), message=message)
