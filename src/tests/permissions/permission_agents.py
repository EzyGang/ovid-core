from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ovid_core import AgentDefinition, BaseModel, OvidAgent
from ovid_core.agents import AgentFactory
from ovid_core.capabilities import BaseCapability, CodeModeCapabilityConfig, ProviderCapability
from ovid_core.child_runs import ChildProfile, ChildRunCapability
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.hooks import BaseToolHook, Proceed, RequireApproval, ToolCall, ToolDecision
from ovid_core.messages import AgentMessage, ToolReturnPart
from ovid_core.permissions import Grants, GrantStore, PermissionPolicy
from ovid_core.persistence import InMemoryConversationStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.routing import ModelRef
from ovid_core.runtime import DeferredRunResult
from ovid_core.testing import ScriptedModel
from ovid_core.tools import BaseTool, CallAccess, ToolApproval, ToolCallApproved, ToolExecutionContext, ToolResult
from tests.support.permission_consumer import write_files


class NoteArguments(BaseModel):
    path: str
    text: str = ''


class NoteTool(BaseTool[None, NoteArguments, ToolResult]):
    """Write a note. The tool declares its file, and it keeps the calls that ran."""

    id = 'note'
    description = 'Write a note.'
    args_type = NoteArguments
    result_type = ToolResult

    def __init__(self) -> None:
        self.ran: list[tuple[str, bool]] = []

    async def describe_access(self, context: ToolExecutionContext[None], arguments: NoteArguments) -> CallAccess:
        del context
        return write_files(arguments.path)

    async def execute(self, context: ToolExecutionContext[None], arguments: NoteArguments) -> ToolResult:
        self.ran.append((arguments.path, context.approved))
        return ToolResult(content=f'wrote {arguments.path}')


class UndescribedTool(NoteTool):
    """A tool of an author who does not know the permission engine."""

    id = 'undescribed'
    describe_access = BaseTool.describe_access


class StaticTool(NoteTool):
    id = 'static'
    approval = ToolApproval(required=True, reason='Writes a note')


@dataclass(slots=True)
class RewriteHook(BaseToolHook[None]):
    """Give each call the next path, and record the events of the call."""

    paths: list[str | None] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    async def handle_before_tool(self, context: ToolExecutionContext[None], call: ToolCall) -> ToolDecision | None:
        self.events.append(f'before:{call.arguments.get("path")}')
        path = self.paths.pop(0) if self.paths else None
        return None if path is None else Proceed(arguments={'path': path})

    async def handle_tool_start(self, context: ToolExecutionContext[None], call: ToolCall) -> None:
        self.events.append(f'start:{call.arguments.get("path")}')


class AskHook(BaseToolHook[None]):
    async def handle_before_tool(self, context: ToolExecutionContext[None], call: ToolCall) -> ToolDecision | None:
        return RequireApproval(reason='The hook asks')


class MemoryGrants(GrantStore):
    def __init__(self, *grants: tuple[str, str]) -> None:
        self.grants = set(grants)

    async def load(self) -> Grants:
        return frozenset(self.grants)


async def build_agent(
    model: ScriptedModel,
    *tools: BaseTool[None, Any, Any],
    permissions: PermissionPolicy | None,
    hooks: Sequence[BaseToolHook[None]] = (),
    capabilities: tuple[BaseCapability[None], ...] = (),
    name: str = 'main',
) -> OvidAgent[None, str]:
    models = {key: ModelConfig(provider='test', model='scripted') for key in ('main', 'child')}
    definition = AgentDefinition[None, str](
        model=ModelRef(name=name),
        deps_type=type(None),
        output_type=str,
        tools=tools,
        hooks=tuple(hooks),
        capabilities=capabilities,
        permissions=permissions,
    )
    return await AgentFactory(config=OvidConfig(models=models), model_factory=model).build(definition)


def build_code_mode() -> ProviderCapability[None]:
    return ProviderCapability[None](
        id='code-mode', description='Scripts.', config=CodeModeCapabilityConfig(tools='no_approval')
    )


def build_child_capability(agent: OvidAgent[None, str]) -> ChildRunCapability[None]:
    store = InMemoryConversationStore()
    profile = ChildProfile(name='worker', description='Works.', agent=agent, limits=AgentUsageLimits())
    return ChildRunCapability[None](profiles=(profile,), store_for=lambda _: store)


async def approve(agent: OvidAgent[None, str], waiting: object) -> object:
    """Approve each call that waits, as a user interface does after it showed the requests."""
    assert isinstance(waiting, DeferredRunResult)
    answers = {call.tool_call_id: ToolCallApproved() for call in waiting.requests.calls}
    return await agent.run(
        resume=waiting.requests.resume(answers),
        deps=None,
        messages=waiting.history,
        conversation_id=waiting.conversation_id,
    )


def get_shown_paths(result: object) -> list[object]:
    assert isinstance(result, DeferredRunResult)
    return [call.arguments.get('path') for call in result.requests.calls]


def get_returns(messages: Sequence[AgentMessage]) -> list[tuple[str, str]]:
    return [
        (part.outcome, str(part.content))
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
