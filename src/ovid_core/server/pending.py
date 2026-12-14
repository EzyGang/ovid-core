import logging

from ovid_core.agent_runtime import PendingContent
from ovid_core.child_runs.models import ChildReportDelivery
from ovid_core.messages.content import TextContent, UserContent
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.errors import _NothingPendingError, _SteerQueueFullError
from ovid_core.server.models import RequestContent


_logger = logging.getLogger(__name__)


class _PendingQueues:
    """Keep content for the next run of each conversation, at most 32 contents for each conversation.

    Steer content and background child reports share one queue and one limit. Each entry keeps its kind, because a
    `continue_pending` run sends only the reports and the steer content waits for the next prompt.
    """

    def __init__(self) -> None:
        self._queues: dict[ConversationId, list[tuple[RequestContent, bool]]] = {}

    def add(self, conversation_id: ConversationId, content: RequestContent, *, is_report: bool = False) -> None:
        queue = self._queues.setdefault(conversation_id, [])
        if len(queue) >= 32:
            raise _SteerQueueFullError
        queue.append((content, is_report))

    def add_report(self, conversation_id: ConversationId, content: str) -> ChildReportDelivery:
        """Keep a report of a background child. A full queue drops it, and the child state still shows the end."""
        try:
            self.add(conversation_id, content, is_report=True)
        except _SteerQueueFullError:
            _logger.warning('The pending queue of conversation %s is full, so a report is lost', conversation_id)
            return 'dropped'

        return 'queued'

    def get_content(self, conversation_id: ConversationId) -> PendingContent:
        return PendingContent(tuple(content for content, _ in self._queues.get(conversation_id, ())))

    def pop_reports(self, conversation_id: ConversationId) -> tuple[RequestContent, ...]:
        """Remove the reports when the `continue_pending` run starts, as the run sends them in its prompt."""
        queue = self._queues.get(conversation_id, [])
        reports = tuple(content for content, is_report in queue if is_report)
        if not reports:
            raise _NothingPendingError

        rest = [entry for entry in queue if not entry[1]]
        if rest:
            self._queues[conversation_id] = rest
        else:
            del self._queues[conversation_id]

        return reports

    def forget_sent(self, conversation_id: ConversationId, pending: PendingContent | None) -> None:
        """Remove the content that a model request carried. Content that arrived during the run stays queued.

        The conversation lock keeps other runs from changing the queue during the run, so the run carried a prefix.
        """
        if pending is None or not pending.sent:
            return

        rest = self._queues.pop(conversation_id)[len(pending.items) :]
        if rest:
            self._queues[conversation_id] = rest

    def drop(self, conversation_id: ConversationId) -> None:
        self._queues.pop(conversation_id, None)


def _build_continued_prompt(items: tuple[RequestContent, ...]) -> str | tuple[UserContent, ...]:
    parts = tuple(part for item in items for part in ((TextContent(content=item),) if isinstance(item, str) else item))
    texts = [part.content for part in parts if isinstance(part, TextContent)]

    return '\n\n'.join(texts) if len(texts) == len(parts) else parts
