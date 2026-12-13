import logging

from ovid_core.agent_runtime import PendingContent
from ovid_core.child_runs.models import ChildReportDelivery
from ovid_core.messages.content import TextContent, UserContent
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.errors import _NothingPendingError, _SteerQueueFullError
from ovid_core.server.models import RequestContent


_logger = logging.getLogger(__name__)


class _PendingQueues:
    """Keep content for the next run of each conversation, at most 32 contents for each conversation."""

    def __init__(self) -> None:
        self._queues: dict[ConversationId, list[RequestContent]] = {}

    def add(self, conversation_id: ConversationId, content: RequestContent) -> None:
        queue = self._queues.setdefault(conversation_id, [])
        if len(queue) >= 32:
            raise _SteerQueueFullError
        queue.append(content)

    def add_report(self, conversation_id: ConversationId, content: str) -> ChildReportDelivery:
        """Keep a report of a background child. A full queue drops it, and the child state still shows the end."""
        try:
            self.add(conversation_id, content)
        except _SteerQueueFullError:
            _logger.warning('The pending queue of conversation %s is full, so a report is lost', conversation_id)
            return 'dropped'

        return 'queued'

    def get_content(self, conversation_id: ConversationId) -> PendingContent:
        return PendingContent(tuple(self._queues.get(conversation_id, ())))

    def forget_sent(self, conversation_id: ConversationId, pending: PendingContent | None) -> None:
        """Remove the content that a model request carried. Content that arrived during the run stays queued."""
        if pending is None or not pending.sent:
            return

        rest = self._queues.pop(conversation_id)[len(pending.items) :]
        if rest:
            self._queues[conversation_id] = rest

    def drop(self, conversation_id: ConversationId) -> None:
        self._queues.pop(conversation_id, None)


def _build_continued_prompt(pending: PendingContent) -> str | tuple[UserContent, ...]:
    """Take the whole queue as the prompt of a `continue_pending` run. Text items join into one text."""
    if not pending.items:
        raise _NothingPendingError

    pending.sent = True
    parts = tuple(
        part for item in pending.items for part in ((TextContent(content=item),) if isinstance(item, str) else item)
    )
    texts = [part.content for part in parts if isinstance(part, TextContent)]

    return '\n\n'.join(texts) if len(texts) == len(parts) else parts
