import threading
from collections.abc import Sequence
from typing import cast

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, CapabilityOrdering
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelRequest
from pydantic_ai.messages import UserPromptPart as PydanticUserPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.run import PendingMessage, PendingMessagePriority

from ovid_core.adapters.pydantic_ai._journal import TranscriptJournalCapability
from ovid_core.adapters.pydantic_ai._request_parts import convert_request_part_to_pydantic
from ovid_core.adapters.pydantic_ai._user_content import convert_enqueue_content_to_pydantic
from ovid_core.agent_runtime import PendingContent
from ovid_core.errors import AgentRunInputError, RunNotActiveError
from ovid_core.messages.content import UserContent
from ovid_core.messages.models import UserPromptPart


class SteeringCapability[Deps](AbstractCapability[Deps]):
    """Send content into a run from outside the run, and give the first model request the pending content.

    Content sent before the run starts waits in a local queue until the run queue replaces it.
    The lock keeps arrival order when a call from another thread meets that replacement.
    """

    def __init__(self, pending: PendingContent | None) -> None:
        self.id = 'ovid_core.steering'
        self._pending = pending
        self._parts = (
            ()
            if pending is None
            else tuple(convert_request_part_to_pydantic(UserPromptPart(content=content)) for content in pending.items)
        )
        self._carried: PendingContent | None = None
        self._queue: list[PendingMessage] = []
        self._lock = threading.Lock()

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(wrapped_by=(TranscriptJournalCapability,))

    async def before_run(self, ctx: RunContext[Deps]) -> None:
        queue = cast(list[PendingMessage], ctx.pending_messages)
        with self._lock:
            for message in self._queue:
                queue.append(message)
            self._queue = queue

    async def before_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Put the pending content before the prompt. The request changes in place, so its history copy keeps it."""
        if not self._parts:
            return request_context

        request = cast(ModelRequest, ctx.messages[-1])
        parts = list(request.parts)
        index = next(
            (index for index, part in enumerate(parts) if isinstance(part, PydanticUserPromptPart)), len(parts)
        )
        parts[index:index] = self._parts
        request.parts = parts
        self._parts = ()
        self._carried = self._pending

        return request_context

    async def prepare_model_request(
        self,
        ctx: RunContext[Deps],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Mark the pending content as sent. The journal commits the request in its own earlier hook."""
        del ctx
        if self._carried is not None:
            self._carried.sent = True

        return request_context

    def enqueue(self, content: str | Sequence[UserContent], priority: PendingMessagePriority) -> str:
        message = PendingMessage.from_content(*convert_enqueue_content_to_pydantic(content), priority=priority)
        if message is None:
            raise AgentRunInputError('Steering content must not be empty')
        try:
            with self._lock:
                self._queue.append(message)
        except UserError as error:
            raise RunNotActiveError('Run is not active') from error

        return message.enqueue_id
