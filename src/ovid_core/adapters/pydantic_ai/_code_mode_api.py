from dataclasses import dataclass, field
from itertools import chain, count
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.function_signature import FunctionSignature
from pydantic_ai.messages import ToolReturn, ToolReturnContent
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool
from pydantic_core import SchemaValidator, core_schema

from ovid_core.adapters.pydantic_ai.effects import ACCESS_KEY
from ovid_core.tools.models import ToolEffect


_API_ARGUMENTS_VALIDATOR = SchemaValidator(
    core_schema.typed_dict_schema({'name': core_schema.typed_dict_field(core_schema.str_schema())})
)


@dataclass(kw_only=True)
class ApiTool[Deps](ToolsetTool[Deps]):
    functions: dict[str, ToolDefinition] = field(default_factory=dict)


class ApiToolset[Deps](WrapperToolset[Deps]):
    async def get_tools(self, ctx: RunContext[Deps]) -> dict[str, ToolsetTool[Deps]]:
        tools = await self.wrapped.get_tools(ctx)
        # The harness puts `_` in each function name that it changes, so a name without `_` can only equal a tool name.
        name = next(name for name in chain(('api',), (f'api{number}' for number in count(2))) if name not in tools)
        api = ApiTool[Deps](
            toolset=self,
            tool_def=ToolDefinition(
                name=name,
                description='Return the signature, the description and the result types of one function.',
                parameters_json_schema={
                    'type': 'object',
                    'properties': {'name': {'type': 'string'}},
                    'required': ['name'],
                },
                return_schema={'type': 'string'},
                sequential=True,
                metadata={
                    'ovid_effect': ToolEffect(kind='read', replay='safe').model_dump(mode='json'),
                    ACCESS_KEY: {'complete': True},
                },
            ),
            max_retries=0,
            args_validator=_API_ARGUMENTS_VALIDATOR,
        )

        return {**tools, name: api}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Deps], tool: ToolsetTool[Deps]
    ) -> ToolReturnContent | ToolReturn[Any]:
        if isinstance(tool, ApiTool):
            return render_function(tool.functions, tool_args['name'])

        return await super().call_tool(name, tool_args, ctx, tool)


def render_function(functions: dict[str, ToolDefinition], name: str) -> str:
    tool_def = functions.get(name)
    if tool_def is None:
        raise ModelRetry(f'Unknown function: {name!r}. Valid names: {", ".join(functions)}.')

    # All functions decide the type names, so that they agree with the names in a type error of the sandbox.
    conflicts = FunctionSignature.get_conflicting_type_names([item.function_signature for item in functions.values()])
    types = FunctionSignature.render_type_definitions([tool_def.function_signature], conflicts)
    signature = tool_def.render_signature('...', is_async=not tool_def.sequential, conflicting_type_names=conflicts)

    return '\n\n'.join((*types, signature))
