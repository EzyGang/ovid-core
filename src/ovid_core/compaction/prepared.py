import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from typing import Any

from ovid_core.messages.models import AgentMessage
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.usage.models import Usage


@dataclass(frozen=True, slots=True)
class PreparedSummary:
    covered: tuple[AgentMessage, ...]
    summary: str
    usage: Usage

    @property
    def cut(self) -> int:
        return len(self.covered)


class PreparedSummaries:
    """Holds one background summary pass for each conversation.

    A finished pass is the ready summary, or `None` after a failure.
    The application that creates the object must close it with `aclose`, which cancels the passes that still run.
    """

    def __init__(self) -> None:
        self._passes: dict[ConversationId, asyncio.Task[PreparedSummary | None]] = {}

    def has_pass(self, conversation_id: ConversationId) -> bool:
        return conversation_id in self._passes

    def start_pass(
        self, conversation_id: ConversationId, preparation: Coroutine[Any, Any, PreparedSummary | None]
    ) -> None:
        self._passes[conversation_id] = asyncio.create_task(preparation)

    async def take_summary(self, conversation_id: ConversationId) -> PreparedSummary | None:
        task = self._passes.pop(conversation_id, None)
        return None if task is None else await task

    async def discard_pass(self, conversation_id: ConversationId) -> None:
        task = self._passes.pop(conversation_id, None)
        if task is None:
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def aclose(self) -> None:
        await asyncio.gather(*(self.discard_pass(conversation_id) for conversation_id in tuple(self._passes)))
