from ovid_core.errors import ToolExecutionError
from ovid_core.hooks.models import ToolCall, ToolDecision
from ovid_core.tools.base import ToolExecutionContext
from ovid_core.tools.models import ToolResult


class BaseToolHook[Deps]:
    async def handle_before_tool(
        self,
        context: ToolExecutionContext[Deps],
        call: ToolCall,
    ) -> ToolDecision | None:
        return None

    async def handle_tool_start(self, context: ToolExecutionContext[Deps], call: ToolCall) -> None:
        """See the final call when nothing can stop it any more, after each hook, permission and approval."""

    async def handle_after_tool(
        self,
        context: ToolExecutionContext[Deps],
        call: ToolCall,
        result: ToolResult,
    ) -> ToolResult | None:
        return None

    async def handle_tool_error(
        self,
        context: ToolExecutionContext[Deps],
        call: ToolCall,
        error: ToolExecutionError,
    ) -> ToolResult | None:
        return None
