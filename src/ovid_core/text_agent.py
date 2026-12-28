from ovid_core.agents import AgentDefinition, AgentFactory, OvidAgent
from ovid_core.capabilities.base import BaseCapability
from ovid_core.config.models import ModelConfig, OvidConfig
from ovid_core.observability import ObservabilityConfig
from ovid_core.policy import AgentRunPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.routing.factory import ModelFactory
from ovid_core.routing.models import ModelRef


async def build_text_agent(
    name: str,
    *,
    model: ModelConfig,
    instructions: str,
    model_factory: ModelFactory | None = None,
    capabilities: tuple[BaseCapability[None], ...] = (),
    policy: AgentRunPolicy = AgentRunPolicy(),
    observability: ObservabilityConfig = ObservabilityConfig(),
    redactor: SecretRedactor | None = None,
) -> OvidAgent[None, str]:
    """Build an agent for one small task that has its own model, such as a title or a summary.

    The agent has no dependencies and returns text. `name` is the model ID that the model factory and the errors get.
    """
    factory = AgentFactory(config=OvidConfig(models={name: model}), model_factory=model_factory)
    definition = AgentDefinition[None, str](
        model=ModelRef(name=name),
        deps_type=type(None),
        output_type=str,
        instructions=(instructions,),
        capabilities=capabilities,
        policy=policy,
        observability=observability,
        redactor=redactor,
    )

    return await factory.build(definition)
