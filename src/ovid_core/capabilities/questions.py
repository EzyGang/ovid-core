from dataclasses import dataclass, field

from pydantic import Field

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.errors import ToolDeferred
from ovid_core.models import BaseModel
from ovid_core.tools.access import CallAccess
from ovid_core.tools.base import BaseTool, ToolExecutionContext
from ovid_core.tools.models import ToolApproval, ToolEffect, ToolResult


class AskUserArguments(BaseModel):
    question: str = Field(min_length=1)
    options: list[str] = Field(default_factory=list)
    allow_free_text: bool = True


class AskUserTool[Deps](BaseTool[Deps, AskUserArguments, ToolResult]):
    id = 'ask_user'
    args_type = AskUserArguments
    result_type = ToolResult
    approval = ToolApproval(required=False)
    effect = ToolEffect(kind='read', replay='safe')
    access = CallAccess(complete=True)
    scriptable = False

    def __init__(self, *, description: str, unattended_answer: str | None) -> None:
        self.description = description
        self._unattended_answer = unattended_answer

    async def execute(self, context: ToolExecutionContext[Deps], arguments: AskUserArguments) -> ToolResult:
        del context, arguments
        if self._unattended_answer is None:
            raise ToolDeferred(kind='question')
        return ToolResult(content=self._unattended_answer)


@dataclass(frozen=True, slots=True, kw_only=True)
class AskUserCapability[Deps](BaseCapability[Deps]):
    """Let the model ask the user a question. The run waits for the answer as a deferred call of the kind `question`.

    With `unattended_answer`, no user is present: the tool returns this text at once and the run continues.
    """

    id: str = field(default='ask_user', init=False)
    description: str = field(default='Blocking questions to the user', init=False)
    tool_description: str = 'Ask the user one blocking question when you cannot infer a decision.'
    unattended_answer: str | None = None
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        tool = AskUserTool[Deps](description=self.tool_description, unattended_answer=self.unattended_answer)
        object.__setattr__(self, 'contributions', CapabilityContributions[Deps](tools=(tool,)))
