from abc import abstractmethod
from typing import Literal, Protocol

from ovid_core.runtime.identifiers import ConversationId


type ReportDelivery = Literal['delivered', 'queued', 'dropped']


class ReportSink(Protocol):
    @abstractmethod
    async def __call__(self, conversation_id: ConversationId, content: str, *, urgent: bool = False) -> ReportDelivery:
        """An active run gets urgent content in its next model request, and other content when it would end."""


class ReportSource(Protocol):
    @abstractmethod
    def bind_report(self, report: ReportSink) -> None: ...
