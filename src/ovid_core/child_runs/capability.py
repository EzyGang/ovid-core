from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import PositiveInt

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.child_runs.background import BackgroundChildRuns
from ovid_core.child_runs.background_tools import TaskCancelTool, TaskCollectTool, TaskStatusTool
from ovid_core.child_runs.message_tools import ChildSendTool, ChildWaitTool, ParentSendTool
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
    'Use task_collect for the full output of a task, and task_cancel to stop a task. '
    'Use relay_send to correct a running background task or to answer its question. '
    'A message from a task arrives by itself.'
)


class _TaskToolset[Deps](BaseToolset[Deps]):
    id = 'child_runs'

    def __init__(
        self, tools: tuple[BaseTool[Deps, Any, Any], ...], max_depth: int, background: BackgroundChildRuns | None
    ) -> None:
        self._tools = tools
        self._max_depth = max_depth
        self._background = background

    async def get_tools(self, context: RunContext[Deps]) -> Sequence[BaseTool[Deps, Any, Any]]:
        depth = child_depth.get()
        if in_background_child.get() or depth >= self._max_depth:
            return ()
        if depth:
            return self._tools[:1]
        if self._background is None:
            return self._tools

        return (*self._tools, ParentSendTool[Deps](self._background, context.conversation_id))


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildRunCapability[Deps](BaseCapability[Deps]):
    """Without `store_for`, the children use the stores of `background`."""

    id: str = field(default='child_runs', init=False)
    description: str = field(default='Child agent runs for self-contained tasks', init=False)
    defer_loading: bool = field(default=False, init=False)
    profiles: tuple[ChildProfile[Deps], ...]
    store_for: Callable[[ConversationId], ChildRunStore] | None = None
    max_running: PositiveInt = 4
    max_depth: PositiveInt = 1
    background: BackgroundChildRuns | None = None
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        background = self.background
        store_for = self.store_for or (background.store_for if background is not None else None)
        if store_for is None:
            raise ValueError('child runs need store_for or background')
        tool = TaskTool[Deps](
            profiles=self.profiles, store_for=store_for, max_running=self.max_running, background=background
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
            toolsets=(_TaskToolset(tools, self.max_depth, background),),
        )
        object.__setattr__(self, 'contributions', contributions)


class _ChildMessageToolset[Deps](BaseToolset[Deps]):
    id = 'child_messages'

    def __init__(self, background: BackgroundChildRuns) -> None:
        self._background = background

    async def get_tools(self, context: RunContext[Deps]) -> Sequence[BaseTool[Deps, Any, Any]]:
        child = self._background.get_active_child(context.conversation_id)
        if child is None:
            return ()

        return ChildSendTool[Deps](self._background, child), ChildWaitTool[Deps](child.inbox)


@dataclass(frozen=True, slots=True, kw_only=True)
class ChildMessagesCapability[Deps](BaseCapability[Deps]):
    """Give a child agent the tools to talk to its parent. Only a run as a background child gets the tools, because
    the parent of a foreground child cannot answer during the `task` call."""

    id: str = field(default='child_messages', init=False)
    description: str = field(default='Messages between a background child and its parent', init=False)
    defer_loading: bool = field(default=False, init=False)
    background: BackgroundChildRuns
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[Deps](toolsets=(_ChildMessageToolset[Deps](self.background),))
        object.__setattr__(self, 'contributions', contributions)
