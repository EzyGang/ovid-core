from pydantic import NonNegativeInt

from ovid_core.messages.models import AgentMessage
from ovid_core.models import BaseModel
from ovid_core.usage.models import Usage


class CompactionResult(BaseModel):
    """`compacted` is `False` when the history has nothing to summarize and stays the same."""

    history: tuple[AgentMessage, ...]
    tokens_before: NonNegativeInt
    tokens_after: NonNegativeInt
    usage: Usage
    compacted: bool
