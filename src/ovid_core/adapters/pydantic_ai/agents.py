from importlib.metadata import version
from typing import Any

from opentelemetry.trace import NoOpTracerProvider, ProxyTracerProvider, get_current_span, get_tracer_provider
from pydantic_ai import Agent, InstrumentationSettings, RunContext
from pydantic_ai.agent import AgentRetries
from pydantic_ai.capabilities import AbstractCapability, SelectModel, WrapRunHandler
from pydantic_ai.models import Model, ModelSelectionContext
from pydantic_ai.run import AgentRunResult

from ovid_core.adapters.pydantic_ai._agent_runtime import PydanticAIAgentRuntime
from ovid_core.adapters.pydantic_ai._instruction_sources import convert_instructions_to_pydantic
from ovid_core.adapters.pydantic_ai._output_limit_recovery import OutputLimitRecoveryCapability
from ovid_core.adapters.pydantic_ai._prefix_changes import PromptPrefixChangesCapability
from ovid_core.adapters.pydantic_ai._provider_retry import ProviderRetryEvents
from ovid_core.adapters.pydantic_ai._redaction import RawResultRedaction, ToolOutcomeRedaction
from ovid_core.adapters.pydantic_ai._tool_collisions import OvidToolCollisionsCapability
from ovid_core.adapters.pydantic_ai._tool_hooks import OvidToolHooksCapability
from ovid_core.adapters.pydantic_ai.compaction import find_manual_compaction
from ovid_core.adapters.pydantic_ai.extensions import adapt_agent_extensions
from ovid_core.adapters.pydantic_ai.models import _resolve_model
from ovid_core.adapters.pydantic_ai.routing import _get_route_primary, _Route, _RouteFallback
from ovid_core.agents import AgentDefinition, AgentRuntime
from ovid_core.errors import AgentConstructionError, OvidCoreError
from ovid_core.redaction import SecretRedactor
from ovid_core.routing.models import ResolvedModel


class _SpanAttributes[Deps](AbstractCapability[Deps]):
    def __init__(self, attributes: dict[str, str]) -> None:
        self.attributes = attributes

    async def wrap_run(self, ctx: RunContext[Deps], *, handler: WrapRunHandler) -> AgentRunResult[Any]:
        del ctx
        get_current_span().set_attributes(self.attributes)

        return await handler()


class DefaultAgentCompiler:
    def compile[Deps, Output](
        self,
        definition: AgentDefinition[Deps, Output],
        resolved: ResolvedModel,
    ) -> AgentRuntime[Deps, Output]:
        runtime = resolved.handle.runtime
        if not isinstance(runtime, Model):
            raise AgentConstructionError('Resolved model is not compatible with the Pydantic AI adapter')

        policy = definition.policy
        redactor = definition.redactor or SecretRedactor()
        try:
            extensions = adapt_agent_extensions(
                definition.capabilities,
                definition.toolsets,
                tools=definition.tools,
                tool_approval=definition.tool_approval,
                has_permissions=definition.permissions is not None,
                retries=policy.retries,
                redactor=redactor,
                context_window=resolved.handle.context_window,
            )
            tool_hooks = OvidToolHooksCapability[Deps](
                hooks=definition.hooks,
                capabilities=definition.capabilities,
                retries=policy.retries,
                redactor=redactor,
                permissions=definition.permissions,
            )
            provider_retry = policy.provider_retry
            observability = definition.observability
            tracing = not isinstance(get_tracer_provider(), ProxyTracerProvider | NoOpTracerProvider)
            instrumented = observability.enabled is True or (observability.enabled == 'auto' and tracing)
            capabilities = (
                # Before the compaction capabilities, because they read the usage of the last response in the request.
                OutputLimitRecoveryCapability[Deps](),
                *extensions.capabilities,
                tool_hooks,
                ProviderRetryEvents[Deps](
                    provider_retry,
                    recovery_delays=() if isinstance(runtime, _Route) else provider_retry.recovery_delays_seconds,
                ),
                *(
                    (
                        _RouteFallback[Deps](
                            resolved.handle, runtime, recovery_delays=provider_retry.recovery_delays_seconds
                        ),
                    )
                    if isinstance(runtime, _Route)
                    else ()
                ),
                PromptPrefixChangesCapability[Deps](),
                OvidToolCollisionsCapability[Deps](),
                *(
                    ()
                    if definition.redactor is None
                    else (RawResultRedaction[Deps](redactor), ToolOutcomeRedaction[Deps](redactor))
                ),
                *(
                    (_SpanAttributes[Deps]({**observability.attributes, 'ovid.core.version': version('ovid-core')}),)
                    if instrumented
                    else ()
                ),
            )
            if resolved.handle.resolve is not None:

                async def select_model(_ctx: ModelSelectionContext[Deps]) -> Model:
                    return _get_route_primary(await _resolve_model(resolved.handle))

                capabilities = (SelectModel(select_model), *capabilities)
            agent = Agent[Deps, Output](
                _get_route_primary(runtime),
                output_type=definition.output_type,
                instructions=convert_instructions_to_pydantic(definition.instructions),
                deps_type=definition.deps_type,
                retries=AgentRetries(tools=policy.retries.tools, output=policy.retries.output),
                toolsets=extensions.toolsets,
                capabilities=capabilities,
                end_strategy=policy.end_strategy,
                tool_timeout=policy.tool_timeout_seconds,
                max_concurrency=policy.max_concurrency,
            )

            if instrumented:
                agent.instrument = InstrumentationSettings(
                    include_binary_content=observability.include_content,
                    include_content=observability.include_content,
                    include_model_request_parameters=observability.include_content,
                )
        except OvidCoreError:
            raise
        except Exception as error:
            raise AgentConstructionError('Pydantic AI agent construction failed') from error

        return PydanticAIAgentRuntime(
            agent=agent,
            policy=policy,
            stream_thinking=definition.observability.stream_thinking,
            compaction=find_manual_compaction(extensions.capabilities, resolved.handle),
            redactor=redactor,
        )
