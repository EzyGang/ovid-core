from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import PositiveInt

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.child_runs.background import BackgroundChildRuns
from ovid_core.child_runs.background_tools import TaskCancelTool, TaskCollectTool, TaskStatusTool
from ovid_core.child_runs.models import ChildProfile, ChildRunStore
from ovid_core.child_runs.run import child_depth, in_background_child
from ovid_core.child_runs.tool import TaskTool
from ovid_core.runtime.context import RunContext
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.base import BaseTool, BaseToolset


_BACKGROUND_INSTRUCTIONS = (
    'Set background to true in task to run a child while you continue other work. '
    'Background tasks that one response starts report together in one message when all of them have ended. '
    'Start tasks in one response when the next step needs all their results, '
    'and in separate responses when each result is useful alone. '
    'Do not call task_status in a loop to wait for a report. '
    'Use task_collect for the full output of a task, and task_cancel to stop a task.'
)


class _TaskToolset[Deps](BaseToolset[Deps]):
    """The tools for background tasks exist only in the top-level run."""

    id = 'child_runs'

    def __init__(self, tools: tuple[BaseTool[Deps, Any, Any], ...], max_depth: int) -> None:
        self._tools = tools
        self._max_depth = max_depth

    async def get_tools(self, context: RunContext[Deps]) -> Sequence[BaseTool[Deps, Any, Any]]:
        del context
        depth = child_depth.get()
        if in_background_child.get() or depth >= self._max_depth:
            return ()

        return self._tools[:1] if depth else self._tools


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildRunCapability[Deps](BaseCapability[Deps]):
    """`store_for` returns the store of the child conversations of one parent conversation.

    With `background`, the `task` tool can start background children, and the background task tools exist.
    """

    id: str = field(default='child_runs', init=False)
    description: str = field(default='Child agent runs for self-contained tasks', init=False)
    defer_loading: bool = field(default=False, init=False)
    profiles: tuple[ChildProfile[Deps], ...]
    store_for: Callable[[ConversationId], ChildRunStore]
    max_running: PositiveInt = 4
    max_depth: PositiveInt = 1
    background: BackgroundChildRuns | None = None
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        background = self.background
        tool = TaskTool[Deps](
            profiles=self.profiles, store_for=self.store_for, max_running=self.max_running, background=background
        )
        roster = '\n'.join(f'- {profile.name}: {profile.description}' for profile in self.profiles)
        instructions = (
            'Use task to give a self-contained part of the work to a child agent. The child does not see this '
            'conversation, so write a complete prompt. Pass the child_conversation_id of an earlier task as resume to '
            f'continue that child. Profiles:\n{roster}'
        )
        tools: tuple[BaseTool[Deps, Any, Any], ...] = (
            (tool,)
            if background is None
            else (
                tool,
                TaskStatusTool[Deps](background),
                TaskCollectTool[Deps](background),
                TaskCancelTool[Deps](background),
            )
        )
        contributions = CapabilityContributions[Deps](
            instructions=(instructions,) if background is None else (instructions, _BACKGROUND_INSTRUCTIONS),
            toolsets=(_TaskToolset(tools, self.max_depth),),
        )
        object.__setattr__(self, 'contributions', contributions)
