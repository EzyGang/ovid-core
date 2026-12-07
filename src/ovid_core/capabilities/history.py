from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from ovid_core.capabilities.base import BaseCapability
from ovid_core.messages.models import AgentMessage
from ovid_core.runtime.context import RunContext


type MessageHistoryProcessor[Deps] = Callable[
    [RunContext[Deps], tuple[AgentMessage, ...]],
    Awaitable[tuple[AgentMessage, ...]],
]


@dataclass(frozen=True, slots=True, kw_only=True)
class HistoryProcessorCapability[Deps](BaseCapability[Deps]):
    processor: MessageHistoryProcessor[Deps]
