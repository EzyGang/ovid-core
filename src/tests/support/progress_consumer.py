import asyncio

from ovid_core import BaseModel
from ovid_core.runtime.context import RunContext
from ovid_core.tools import BaseTool, BaseToolset, ToolExecutionContext, ToolResult


class BuildArguments(BaseModel):
    target: str


class BuildTool(BaseTool[None, BuildArguments, ToolResult]):
    id = 'build'
    description = 'Build a target.'
    args_type = BuildArguments
    result_type = ToolResult

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.release.set()
        self.cancelled = False

    async def execute(self, context: ToolExecutionContext[None], arguments: BuildArguments) -> ToolResult:
        await context.report_progress('50%', progress=0.5)
        await context.emit('build.target', {'target': arguments.target})
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        await context.report_progress('linked', data={'files': 3})

        return ToolResult(content=f'built {arguments.target}')


class BuildToolset(BaseToolset[None]):
    id = 'builds'

    def __init__(self, tool: BuildTool) -> None:
        self._tool = tool

    async def get_tools(self, context: RunContext[None]) -> tuple[BuildTool]:
        del context
        return (self._tool,)
