from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import PositiveInt

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.child_runs.models import ChildProfile, ChildRunStore
from ovid_core.child_runs.tool import TaskTool, child_depth
from ovid_core.runtime.context import RunContext
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.base import BaseTool, BaseToolset


class _TaskToolset[Deps](BaseToolset[Deps]):
    id = 'child_runs'

    def __init__(self, tool: TaskTool[Deps], max_depth: int) -> None:
        self._tool = tool
        self._max_depth = max_depth

    async def get_tools(self, context: RunContext[Deps]) -> Sequence[BaseTool[Deps, Any, Any]]:
        del context
        return (self._tool,) if child_depth.get() < self._max_depth else ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildRunCapability[Deps](BaseCapability[Deps]):
    """`store_for` returns the store of the child conversations of one parent conversation."""

    id: str = field(default='child_runs', init=False)
    description: str = field(default='Child agent runs for self-contained tasks', init=False)
    defer_loading: bool = field(default=False, init=False)
    profiles: tuple[ChildProfile[Deps], ...]
    store_for: Callable[[ConversationId], ChildRunStore]
    max_running: PositiveInt = 4
    max_depth: PositiveInt = 1
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        tool = TaskTool[Deps](profiles=self.profiles, store_for=self.store_for, max_running=self.max_running)
        roster = '\n'.join(f'- {profile.name}: {profile.description}' for profile in self.profiles)
        instructions = (
            'Use task to give a self-contained part of the work to a child agent. The child does not see this '
            'conversation, so write a complete prompt. Pass the child_conversation_id of an earlier task as resume to '
            f'continue that child. Profiles:\n{roster}'
        )
        contributions = CapabilityContributions[Deps](
            instructions=(instructions,),
            toolsets=(_TaskToolset(tool, self.max_depth),),
        )
        object.__setattr__(self, 'contributions', contributions)
