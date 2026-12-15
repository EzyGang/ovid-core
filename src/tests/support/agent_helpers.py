from collections.abc import Callable

from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel

from ovid_core import AgentFactory, DefaultAgentCompiler
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.mcp import MCPOAuthRecord, MCPServerConfig
from ovid_core.oauth import TokenStore
from ovid_core.routing import ModelCapabilities, ModelHandle, ModelRuntime


RETRY_SLEEP = 'pydantic_ai.capabilities.retry_on_model_errors._agent_graph_sleep'
FALLBACK_SLEEP = 'pydantic_ai.capabilities.model_fallback._agent_graph_sleep'


class RuntimeFactory:
    def __init__(self, runtimes: dict[str, ModelRuntime]) -> None:
        self.runtimes = runtimes

    async def build(self, *, model_id: str, config: ModelConfig) -> ModelHandle:
        del config
        runtime = self.runtimes[model_id]

        return ModelHandle(
            model_id=model_id,
            model_name=runtime.model_name,
            capabilities=ModelCapabilities(
                tools=True,
                json_schema_output=True,
                json_object_output=True,
                image_output=False,
                thinking=False,
            ),
            runtime=runtime,
            context_window=1_000,
        )


class UnsupportedRuntime:
    @property
    def model_name(self) -> str:
        return 'unsupported'


def fail_request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info
    raise ModelAPIError('failing', 'provider-secret')


def create_agent_factory(
    runtimes: dict[str, ModelRuntime],
    *,
    route: bool = False,
    compiler: DefaultAgentCompiler | None = None,
    mcp_servers: tuple[MCPServerConfig, ...] = (),
    mcp_token_stores: Callable[[MCPServerConfig], TokenStore[MCPOAuthRecord]] | None = None,
) -> AgentFactory:
    models = {model_id: {'provider': 'test', 'model': model_id} for model_id in runtimes}
    routes = {'answer': {'models': tuple(runtimes)}} if route else {}
    config = OvidConfig.model_validate({'models': models, 'routes': routes, 'mcp_servers': mcp_servers})
    return AgentFactory(
        config=config,
        model_factory=RuntimeFactory(runtimes),
        compiler=compiler or DefaultAgentCompiler(),
        mcp_token_stores=mcp_token_stores,
    )


def create_structured_test_model() -> TestModel:
    return TestModel(
        call_tools=['add'],
        custom_output_args={'value': 'done'},
        model_name='working',
    )
