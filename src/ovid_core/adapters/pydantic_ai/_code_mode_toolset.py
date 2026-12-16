from typing import Any, Literal, cast

from pydantic import JsonValue
from pydantic_ai import RunContext
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

from ovid_core.adapters.pydantic_ai.effects import resolve_effect
from ovid_core.models import BaseModel


RUN_CODE_TOOL_NAME = 'run_code'

type CodeCallOutcome = Literal['succeeded', 'failed', 'denied', 'not_finished']


class CodeCall(BaseModel):
    tool_call_id: str
    tool_name: str
    arguments: JsonValue
    outcome: CodeCallOutcome = 'not_finished'
    error: str | None = None


def is_code_only(tool_def: ToolDefinition) -> bool:
    return (tool_def.metadata or {}).get('ovid_mcp_exposure') == 'code'


def is_scriptable(ctx: RunContext[Any], tool_def: ToolDefinition) -> bool:
    del ctx
    if is_code_only(tool_def):
        return True

    opted_out = (tool_def.metadata or {}).get('ovid_scriptable', True) is False
    effect = resolve_effect(tool_def)
    return tool_def.kind == 'function' and (effect.kind, effect.replay) == ('read', 'safe') and not opted_out


def cut_strings(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return value[:2_000]
    if isinstance(value, list):
        return [cut_strings(item) for item in value]
    if isinstance(value, dict):
        return {key: cut_strings(item) for key, item in value.items()}

    return value


class OvidCodeModeToolset[Deps](WrapperToolset[Deps]):
    async def get_tools(self, ctx: RunContext[Deps]) -> dict[str, ToolsetTool[Deps]]:
        code_tools = await self.wrapped.get_tools(ctx)
        source = cast(WrapperToolset[Deps], self.wrapped).wrapped
        tools = {name: tool for name, tool in (await source.get_tools(ctx)).items() if not is_code_only(tool.tool_def)}

        return {**tools, RUN_CODE_TOOL_NAME: code_tools[RUN_CODE_TOOL_NAME]}


def describe_failure(message: str, calls: dict[str, CodeCall]) -> str:
    # The harness lists the started calls itself after a sandbox limit or a session reset.
    if not calls or 'nested tool calls started before execution stopped' in message:
        return message

    lines = '\n'.join(f'- {call.tool_name}: {call.outcome}' for call in calls.values())
    return f'{message}\n\nTool calls made before the failure:\n{lines}'
