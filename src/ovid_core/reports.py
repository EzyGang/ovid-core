from abc import abstractmethod
from collections.abc import Awaitable, Callable
from typing import Literal, Protocol

from ovid_core.runtime.identifiers import ConversationId


type ReportDelivery = Literal['delivered', 'queued', 'dropped']
type ReportSink = Callable[[ConversationId, str], Awaitable[ReportDelivery]]


class ReportSource(Protocol):
    @abstractmethod
    def bind_report(self, report: ReportSink) -> None: ...
