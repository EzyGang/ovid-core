from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, ValidatedToolArgs
from pydantic_ai.messages import LoadCapabilityReturnPart, ToolCallPart, ToolReturn, ToolSearchReturnPart
from pydantic_ai.tools import ToolDefinition

from ovid_core.adapters.pydantic_ai._code_mode import current_code_parent
from ovid_core.adapters.pydantic_ai._tool_execution import (
    convert_tool_result_from_pydantic,
    convert_tool_result_to_pydantic,
)
from ovid_core.capabilities.output_limits import ToolOutputLimitsCapability
from ovid_core.runtime.identifiers import ConversationId


# Pydantic AI reads the structured content of these results from history to know the loaded capabilities and tools.
_KEPT_TOOL_KINDS = frozenset({LoadCapabilityReturnPart.tool_kind, ToolSearchReturnPart.tool_kind})


class ToolOutputLimitsAdapter[Deps](AbstractCapability[Deps]):
    """Reduce each tool result once, when the tool returns it, so history keeps only the reduced result."""

    def __init__(self, source: ToolOutputLimitsCapability[Deps]) -> None:
        self.id, self.description, self.defer_loading = source.id, source.description, source.defer_loading
        self._settings = source

    async def after_tool_execute[Result](
        self,
        ctx: RunContext[Deps],
        *,
        call: ToolCallPart,
        tool_def: ToolDefinition,
        args: ValidatedToolArgs,
        result: Result,
    ) -> Result | ToolReturn[Any]:
        del args
        parent = current_code_parent.get()
        # A script gets each nested result in full. Only the `run_code` result reaches the model.
        if tool_def.tool_kind in _KEPT_TOOL_KINDS or parent not in (None, call.tool_call_id):
            return result

        conversation_id = ConversationId.model_validate(ctx.conversation_id)
        current = convert_tool_result_from_pydantic(result)
        limited = await self._settings.limit_result(conversation_id, call.tool_name, current)

        return result if limited is None else convert_tool_result_to_pydantic(limited)
