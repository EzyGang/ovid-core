from collections.abc import Callable
from uuid import uuid4

from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from ovid_core import (
    AgentDefinition,
    AgentFactory,
    AgentRunPolicy,
    DefaultAgentCompiler,
    ObservabilityConfig,
    OvidAgent,
)
from ovid_core.capabilities import BaseCapability
from ovid_core.capabilities.base import InstructionSource
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.hooks import BaseToolHook
from ovid_core.mcp import MCPOAuthRecord, MCPServerConfig
from ovid_core.oauth import TokenStore
from ovid_core.redaction import SecretRedactor
from ovid_core.routing import ModelCapabilities, ModelHandle, ModelRef, ModelRuntime
from ovid_core.tools import BaseToolset
from tests.support.agent_consumer import AgentDependencies


RETRY_SLEEP = 'pydantic_ai.capabilities.retry_on_model_errors._agent_graph_sleep'
FALLBACK_SLEEP = 'pydantic_ai.capabilities.model_fallback._agent_graph_sleep'


class RuntimeFactory:
    """`context_window` is the window of each model that does not know its own window."""

    def __init__(self, runtimes: dict[str, ModelRuntime], *, context_window: int | None = 1_000) -> None:
        self.runtimes = runtimes
        self._context_window = context_window

    async def build(self, *, model_id: str, config: ModelConfig) -> ModelHandle:
        del config
        runtime = self.runtimes[model_id]
        known_window = runtime.context_window if isinstance(runtime, Model) else None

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
            context_window=known_window or self._context_window,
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
    context_window: int | None = 1_000,
) -> AgentFactory:
    models = {model_id: {'provider': 'test', 'model': model_id} for model_id in runtimes}
    routes = {'answer': {'models': tuple(runtimes)}} if route else {}
    config = OvidConfig.model_validate({'models': models, 'routes': routes, 'mcp_servers': mcp_servers})
    return AgentFactory(
        config=config,
        model_factory=RuntimeFactory(runtimes, context_window=context_window),
        compiler=compiler or DefaultAgentCompiler(),
        mcp_token_stores=mcp_token_stores,
    )


async def build_agent[Deps](
    model: Model,
    deps_type: type[Deps] = type(None),
    *,
    instructions: tuple[InstructionSource[Deps], ...] = (),
    capabilities: tuple[BaseCapability[Deps], ...] = (),
    toolsets: tuple[BaseToolset[Deps], ...] = (),
    hooks: tuple[BaseToolHook[Deps], ...] = (),
    policy: AgentRunPolicy = AgentRunPolicy(),
    observability: ObservabilityConfig = ObservabilityConfig(),
    redactor: SecretRedactor | None = None,
) -> OvidAgent[Deps, str]:
    """Build an agent with a text output that runs on one model."""
    definition = AgentDefinition[Deps, str](
        model=ModelRef(name='primary'),
        deps_type=deps_type,
        output_type=str,
        instructions=instructions,
        capabilities=capabilities,
        toolsets=toolsets,
        hooks=hooks,
        policy=policy,
        observability=observability,
        redactor=redactor,
    )

    return await create_agent_factory({'primary': model}).build(definition)


def create_structured_test_model() -> TestModel:
    return TestModel(
        call_tools=['add'],
        custom_output_args={'value': 'done'},
        model_name='working',
    )


def build_upstream_context(
    *,
    approved: bool = False,
    approval_metadata: object = None,
    usage: RunUsage | None = None,
) -> PydanticRunContext[AgentDependencies]:
    return PydanticRunContext(
        deps=AgentDependencies(prefix='sum'),
        model=TestModel(),
        usage=usage or RunUsage(),
        tool_call_id='call-1',
        tool_name='add',
        tool_call_approved=approved,
        tool_call_metadata=approval_metadata,
        run_id=str(uuid4()),
        conversation_id=str(uuid4()),
    )
