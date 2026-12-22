from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from pydantic import JsonValue
from pydantic_ai import RunContext
from pydantic_ai.messages import InstructionPart
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai_harness.code_mode import CodeModeToolset
from pydantic_ai_harness.code_mode._toolset import _RunCodeTool

from ovid_core.adapters.pydantic_ai._code_mode_api import ApiTool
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


@dataclass
class OvidCodeModeToolset[Deps](CodeModeToolset[Deps]):
    _short_catalog: str = field(default='', init=False, repr=False)

    async def get_tools(self, ctx: RunContext[Deps]) -> dict[str, ToolsetTool[Deps]]:
        run_code = cast(_RunCodeTool[Deps], (await super().get_tools(ctx))[RUN_CODE_TOOL_NAME])
        api = next(tool for tool in run_code.wrapped_tools.values() if isinstance(tool, ApiTool))
        api.functions = run_code.callable_defs
        self._short_catalog = render_catalog(run_code.callable_defs, api_name=api.tool_def.name)
        direct = {
            name: tool
            for name, tool in run_code.wrapped_tools.items()
            if tool is not api and not is_code_only(tool.tool_def)
        }

        return {**direct, RUN_CODE_TOOL_NAME: run_code}

    async def get_instructions(self, ctx: RunContext[Deps]) -> list[InstructionPart]:
        parts = await super().get_instructions(ctx)
        *relayed, catalog = [parts] if isinstance(parts, InstructionPart) else cast(Sequence[InstructionPart], parts)

        return [*relayed, replace(catalog, content=self._short_catalog)]


def render_catalog(functions: dict[str, ToolDefinition], *, api_name: str) -> str:
    if functions.keys() == {api_name}:
        return ''

    direct = [name for name, tool_def in functions.items() if name != api_name and not is_code_only(tool_def)]
    code_only: defaultdict[str | None, list[str]] = defaultdict(list)
    for name, tool_def in functions.items():
        if is_code_only(tool_def):
            # Pydantic AI sets the capability ID, and the capability of an MCP server has the ID of the server.
            code_only[tool_def.capability_id].append(name)

    synchronous = ', '.join(name for name, tool_def in functions.items() if tool_def.sequential)
    sections = [
        'A `run_code` script can call the functions below. They are already defined. Do not define or import them. '
        'All arguments are keyword-only. '
        f'Call these functions without `await`: {synchronous}. Call each other function with `await`.',
        'To run calls at the same time, first `import asyncio`, then use `await asyncio.gather(...)` '
        'with positional awaitables only.',
        f"`{api_name}(name='<function>')` returns the signature, the description and the result types of a function.",
    ]
    if direct:
        sections.append(
            f'Functions that are also direct tools: {", ".join(direct)}. '
            'Each one takes the arguments of the direct tool with the same name. '
            'Its result can have a different shape than the text of the direct tool.'
        )
    if code_only:
        servers = '\n'.join(f'- MCP server `{server}`: {", ".join(names)}' for server, names in code_only.items())
        sections.append(
            f'Functions without a direct tool. A script must look up each one with `{api_name}` first:\n{servers}'
        )

    return '\n\n'.join(sections)


def describe_failure(message: str, calls: dict[str, CodeCall]) -> str:
    # The harness lists the started calls itself after a sandbox limit or a session reset.
    if not calls or 'nested tool calls started before execution stopped' in message:
        return message

    lines = '\n'.join(f'- {call.tool_name}: {call.outcome}' for call in calls.values())
    return f'{message}\n\nTool calls made before the failure:\n{lines}'
