from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, cast

from pydantic import JsonValue
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred
from pydantic_ai.messages import InstructionPart, ToolCallPart
from pydantic_ai.tool_manager import ToolManager
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_ai_harness.code_mode import CodeModeToolset
from pydantic_ai_harness.code_mode._toolset import RunCodeExecution, _RunCodeTool
from pydantic_core import to_jsonable_python

from ovid_core.adapters.pydantic_ai._code_mode_api import ApiTool
from ovid_core.adapters.pydantic_ai._events import OvidCapabilityToolEvent
from ovid_core.adapters.pydantic_ai.effects import ACCESS_KEY, resolve_effect
from ovid_core.messages.arguments import cut_strings
from ovid_core.models import BaseModel
from ovid_core.redaction import SecretRedactor


RUN_CODE_TOOL_NAME = 'run_code'

type CodeCallOutcome = Literal['succeeded', 'failed', 'denied', 'not_finished']


class CodeCall(BaseModel):
    tool_call_id: str
    tool_name: str
    arguments: JsonValue
    outcome: CodeCallOutcome = 'not_finished'
    error: str | None = None
    changed_paths: tuple[str, ...] = ()


def is_code_only(tool_def: ToolDefinition) -> bool:
    return (tool_def.metadata or {}).get('ovid_mcp_exposure') == 'code'


def is_scriptable(tools: Literal['read_only', 'no_approval'], ctx: RunContext[Any], tool_def: ToolDefinition) -> bool:
    del ctx
    metadata = tool_def.metadata or {}
    if tool_def.kind != 'function' or metadata.get('ovid_approval', {}).get('required') is True:
        return False
    if is_code_only(tool_def):
        return True
    if metadata.get('ovid_scriptable', True) is False:
        return False

    effect = resolve_effect(tool_def)
    return tools == 'no_approval' or (effect.kind, effect.replay) == ('read', 'safe')


@dataclass
class OvidCodeModeToolset[Deps](CodeModeToolset[Deps]):
    calls: dict[str, dict[str, CodeCall]] = field(kw_only=True, repr=False)
    redactor: SecretRedactor = field(kw_only=True, repr=False)
    _short_catalog: str = field(default='', init=False, repr=False)

    async def get_tools(self, ctx: RunContext[Deps]) -> dict[str, ToolsetTool[Deps]]:
        run_code = cast(_RunCodeTool[Deps], (await super().get_tools(ctx))[RUN_CODE_TOOL_NAME])
        # The harness runs a sequential function alone, in script order. The direct tool keeps its parallel calls.
        run_code.callable_defs = {
            name: replace(tool_def, sequential=tool_def.sequential or resolve_effect(tool_def).kind != 'read')
            for name, tool_def in run_code.callable_defs.items()
        }
        api = next(tool for tool in run_code.wrapped_tools.values() if isinstance(tool, ApiTool))
        api.functions = run_code.callable_defs
        self._short_catalog = render_catalog(run_code.callable_defs, api_name=api.tool_def.name)
        direct = {
            name: tool
            for name, tool in run_code.wrapped_tools.items()
            if tool is not api and not is_code_only(tool.tool_def)
        }

        # The hooks and the permission policy see each call of the script itself.
        metadata = {**(run_code.tool_def.metadata or {}), ACCESS_KEY: {'complete': True}}
        run_code.tool_def = replace(run_code.tool_def, metadata=metadata)
        return {**direct, RUN_CODE_TOOL_NAME: run_code}

    async def get_instructions(self, ctx: RunContext[Deps]) -> list[InstructionPart]:
        parts = await super().get_instructions(ctx)
        *relayed, catalog = [parts] if isinstance(parts, InstructionPart) else cast(Sequence[InstructionPart], parts)

        return [*relayed, replace(catalog, content=self._short_catalog)]

    async def _run_tool_call(
        self,
        ctx: RunContext[Deps],
        execution: RunCodeExecution,
        tool_manager: ToolManager[Deps],
        sandbox_name: str,
        call_part: ToolCallPart,
    ) -> JsonValue:
        """Record one call of a script. Only this method sees the final result, after all approval answerers ran."""
        name = call_part.tool_name
        arguments = cut_strings(
            to_jsonable_python(call_part.args_as_dict(), fallback=str), max_chars=2_000, redact=self.redactor.redact
        )
        call = CodeCall(tool_call_id=call_part.tool_call_id, tool_name=name, arguments=arguments)
        await self._record(ctx, execution, call, 'started')
        try:
            result = await super()._run_tool_call(ctx, execution, tool_manager, sandbox_name, call_part)
        except Exception as error:
            deferral = error.__cause__
            if isinstance(deferral, ApprovalRequired | CallDeferred):
                need = 'the approval of the user, and a script cannot ask for it'
                if isinstance(deferral, CallDeferred):
                    need = 'an answer from outside the run, and a script cannot wait for it'
                tool_def = tool_manager.get_tool_def(name)
                direct = '' if tool_def is None or is_code_only(tool_def) else f' Call `{name}` directly.'
                refusal = f'`{name}` needs {need}.{direct}'
                await self._finish(ctx, execution, call, 'denied', refusal)
                raise RuntimeError(refusal) from error

            returned = execution.nested_returns.get(call.tool_call_id)
            denied = returned is not None and returned.outcome == 'denied'
            await self._finish(
                ctx, execution, call, 'denied' if denied else 'failed', str(returned.content if denied else error)
            )
            raise

        await self._finish(ctx, execution, call, 'succeeded', None)
        return result

    async def _finish(
        self,
        ctx: RunContext[Deps],
        execution: RunCodeExecution,
        call: CodeCall,
        outcome: CodeCallOutcome,
        error: str | None,
    ) -> None:
        returned = execution.nested_returns.get(call.tool_call_id)
        metadata = None if returned is None else returned.metadata
        changed = metadata.get('changed_paths') if isinstance(metadata, dict) else None
        # An MCP server controls the metadata of its results.
        if not isinstance(changed, list) or not all(isinstance(path, str) for path in changed):
            changed = ()
        update = {
            'outcome': outcome,
            'error': None if error is None else self.redactor.redact(error)[:500],
            'changed_paths': tuple(changed),
        }
        await self._record(ctx, execution, call.model_copy(update=update), outcome)

    async def _record(self, ctx: RunContext[Deps], execution: RunCodeExecution, call: CodeCall, state: str) -> None:
        parent = execution.parent_tool_call_id
        self.calls.setdefault(parent, {})[call.tool_call_id] = call
        payload: dict[str, JsonValue] = {
            'nested_tool_call_id': call.tool_call_id,
            'tool_name': call.tool_name,
            'state': state,
            'error': call.error,
            'changed_paths': list(call.changed_paths),
        }
        assert self.capability is not None
        await ctx.emit(
            OvidCapabilityToolEvent(
                event='code_mode.call',
                payload=payload,
                owner_capability_id=self.capability.id,
                tool_call_id=parent,
                tool_name=RUN_CODE_TOOL_NAME,
            )
        )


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
    # The harness lists the started calls itself after a sandbox limit or a session reset, without the changed files.
    listed = 'nested tool calls started before execution stopped' in message
    lines = [
        f'- {call.tool_name}: {call.outcome}' + (f' ({", ".join(call.changed_paths)})' if call.changed_paths else '')
        for call in calls.values()
        if call.changed_paths or not listed
    ]
    if not lines:
        return message

    title = 'Files changed before the failure' if listed else 'Tool calls made before the failure'
    return '\n'.join((f'{message}\n\n{title}:', *lines))
