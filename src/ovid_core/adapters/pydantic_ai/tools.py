from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from types import TracebackType
from typing import Any, cast

from pydantic import JsonValue, ValidationError
from pydantic_ai import AgentModelSettings
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolReturn
from pydantic_ai.models import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_core import SchemaValidator, core_schema

from ovid_core.adapters.pydantic_ai._events import PydanticAIToolEvents
from ovid_core.adapters.pydantic_ai._instruction_sources import PydanticInstruction, convert_instructions_to_pydantic
from ovid_core.adapters.pydantic_ai._tool_context import build_run_context_from_pydantic
from ovid_core.adapters.pydantic_ai._tool_execution import convert_tool_result_to_pydantic, execute_tool
from ovid_core.capabilities.base import BaseCapability, CapabilityModelSettings
from ovid_core.errors import ExtensionCollisionError, ToolExecutionError
from ovid_core.policy import AgentRetryPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.context import RunContext
from ovid_core.tools.base import BaseTool, BaseToolset, build_json_schema
from ovid_core.tools.models import ToolApproval


_ANY_VALIDATOR = SchemaValidator(core_schema.any_schema())


@dataclass(kw_only=True)
class _BoundToolsetTool[Deps](ToolsetTool[Deps]):
    source_tool: BaseTool[Deps, Any, Any]


@dataclass(kw_only=True)
class PydanticAIToolsetAdapter[Deps](AbstractToolset[Deps]):
    source: BaseToolset[Deps]
    tool_approval: ToolApproval | None = None
    has_permissions: bool = False
    capability_id: str | None = None
    deferred_capability_id: str | None = None
    retries: AgentRetryPolicy = AgentRetryPolicy()
    redactor: SecretRedactor = field(default_factory=SecretRedactor, repr=False)
    _listed: dict[str, BaseTool[Deps, Any, Any]] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def id(self) -> str:
        return self.source.id

    async def for_run(self, ctx: PydanticRunContext[Deps]) -> AbstractToolset[Deps]:
        return replace(self, source=await self.source.prepare_for_run(build_run_context_from_pydantic(ctx)))

    async def for_run_step(self, ctx: PydanticRunContext[Deps]) -> AbstractToolset[Deps]:
        source = await self.source.prepare_for_step(build_run_context_from_pydantic(ctx))
        if source is self.source:
            return self

        return replace(self, source=source)

    async def __aenter__(self) -> PydanticAIToolsetAdapter[Deps]:
        await self.source.__aenter__()
        return self

    async def __aexit__(self, *args: object) -> bool | None:
        exception_type, exception, traceback = args
        return await self.source.__aexit__(
            cast(type[BaseException] | None, exception_type),
            cast(BaseException | None, exception),
            cast(TracebackType | None, traceback),
        )

    async def get_tools(self, ctx: PydanticRunContext[Deps]) -> dict[str, ToolsetTool[Deps]]:
        self._listed = _index_unique_tools(await self.source.get_tools(build_run_context_from_pydantic(ctx)))

        return {
            name: _BoundToolsetTool[Deps](
                toolset=self,
                tool_def=_build_tool_definition(
                    source_tool,
                    tool_approval=self.tool_approval,
                    has_permissions=self.has_permissions,
                    capability_id=self.capability_id,
                    deferred_capability_id=self.deferred_capability_id,
                ),
                max_retries=self.retries.tools,
                args_validator=_ANY_VALIDATOR,
                source_tool=source_tool,
            )
            for name, source_tool in self._listed.items()
        }

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: PydanticRunContext[Deps],
        tool: ToolsetTool[Deps],
    ) -> ToolReturn[Any]:
        if not isinstance(tool, _BoundToolsetTool) or tool.toolset is not self:
            raise ToolExecutionError(f'Tool {name!r} is not available for this model step')

        events = PydanticAIToolEvents(
            ctx=ctx,
            capability_id=self.capability_id,
            deferred_capability_id=self.deferred_capability_id,
            redactor=self.redactor,
        )
        return convert_tool_result_to_pydantic(
            await execute_tool(name, tool.source_tool, tool_args, ctx, self.retries, events, self.redactor)
        )

    def get_listed_tool(self, name: str) -> BaseTool[Deps, Any, Any] | None:
        """Return the tool of the latest listing with the given wire name."""
        return self._listed.get(name)

    def get_idempotency_key(self, name: str, arguments: dict[str, Any]) -> str | None:
        """Return the idempotency key of a call to a tool of the latest listing.

        Returns `None` for a tool that the listing does not contain and for arguments that are not valid.
        """
        tool = self._listed.get(name)
        if tool is None:
            return None
        try:
            return tool.get_idempotency_key(tool.args_type.model_validate(arguments))
        except ValidationError:
            return None


class _StaticToolset[Deps](BaseToolset[Deps]):
    def __init__(self, *, id: str, tools: Sequence[BaseTool[Deps, Any, Any]]) -> None:
        self.id = id
        self._tools = tuple(tools)

    async def get_tools(self, context: RunContext[Deps]) -> Sequence[BaseTool[Deps, Any, Any]]:
        del context
        return self._tools


class PydanticAICapabilityAdapter[Deps](AbstractCapability[Deps]):
    def __init__(self, source: BaseCapability[Deps]) -> None:
        self.id = source.id
        self.description = source.description
        self.defer_loading = source.defer_loading
        self._instructions = convert_instructions_to_pydantic(source.contributions.instructions)
        self._model_settings = source.contributions.model_settings

    def get_instructions(self) -> list[PydanticInstruction[Deps]] | None:
        return list(self._instructions) if self._instructions else None

    def get_model_settings(self) -> AgentModelSettings[Deps] | None:
        source = self._model_settings
        if isinstance(source, CapabilityModelSettings):
            return cast(ModelSettings, dict(source.values)) if source.values else None

        def build_model_settings(ctx: PydanticRunContext[Deps]) -> ModelSettings:
            settings = source(build_run_context_from_pydantic(ctx))
            return cast(ModelSettings, dict(settings.values) if settings is not None else {})

        return build_model_settings


def _index_unique_tools[Deps](tools: Sequence[BaseTool[Deps, Any, Any]]) -> dict[str, BaseTool[Deps, Any, Any]]:
    result: dict[str, BaseTool[Deps, Any, Any]] = {}
    for tool in tools:
        name = _get_wire_name(tool)
        if not name or name in result:
            raise ExtensionCollisionError(f'Duplicate or empty effective tool name: {name!r}')
        result[name] = tool

    return result


def _build_tool_definition(
    tool: BaseTool[Any, Any, Any],
    *,
    tool_approval: ToolApproval | None,
    has_permissions: bool,
    capability_id: str | None,
    deferred_capability_id: str | None,
) -> ToolDefinition:
    presentation = tool.presentation
    approval = tool_approval if tool_approval is not None else tool.approval
    metadata: dict[str, JsonValue] = {
        'ovid_approval': approval.model_dump(mode='json'),
        'ovid_effect': tool.effect.model_dump(mode='json'),
    }
    if not tool.scriptable:
        metadata['ovid_scriptable'] = False
    if capability_id is not None:
        metadata['ovid_capability_id'] = capability_id
    if presentation.input_format != 'json' or presentation.grammar is not None:
        metadata['ovid_input_format'] = presentation.input_format
    if presentation.grammar is not None:
        metadata['ovid_grammar'] = {
            'syntax': presentation.grammar.syntax,
            'definition': presentation.grammar.definition,
        }

    script_result = tool.script_result_type

    return ToolDefinition(
        name=_get_wire_name(tool),
        description=tool.description,
        parameters_json_schema=build_json_schema(tool.args_type),
        # `{}` is any JSON value. Pydantic AI sends no return schema to the provider without an opt-in.
        return_schema={} if script_result is None else build_json_schema(script_result, 'serialization'),
        # A permission policy asks after the hooks, so the call must start and reach them first.
        kind='unapproved' if approval.required and not has_permissions else 'function',
        metadata=metadata,
        timeout=tool.timeout_seconds,
        defer_loading=tool.defer_loading or deferred_capability_id is not None,
        capability_id=deferred_capability_id,
    )


def _get_wire_name(tool: BaseTool[Any, Any, Any]) -> str:
    return tool.presentation.wire_name or tool.id
