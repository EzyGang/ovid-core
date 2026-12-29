from dataclasses import dataclass, field
from typing import Self, cast

import pytest
from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability, WrapperCapability
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core.adapters.pydantic_ai import adapt_integration_capability, wrap_pydantic_ai_capability
from tests.support.agent_helpers import build_agent


@dataclass
class RecordingCapability(AbstractCapability[None]):
    events: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return False

    async def for_run(self, ctx: RunContext[None]) -> Self:
        del ctx
        self.events.append('for_run')

        return self

    async def before_run(self, ctx: RunContext[None]) -> None:
        del ctx
        self.events.append('before_run')


def test_pydantic_ai_capability_derives_non_deferred_id_without_changing_the_source() -> None:
    source = RecordingCapability(description='Record the run.')
    capability = wrap_pydantic_ai_capability(source)
    adapted = adapt_integration_capability(capability)

    assert (capability.id, capability.description) == ('recording_capability', 'Record the run.')
    assert source.id is None
    assert isinstance(adapted, WrapperCapability)
    assert adapted.id == 'recording_capability'
    assert adapted.wrapped is source


def test_pydantic_ai_capability_rejects_invalid_values() -> None:
    invalid = cast(AbstractCapability[None], cast(object, 'invalid'))

    with pytest.raises(TypeError, match='AbstractCapability'):
        wrap_pydantic_ai_capability(invalid)
    with pytest.raises(ValueError, match='explicit ID'):
        wrap_pydantic_ai_capability(RecordingCapability(defer_loading=True))
    for capability_id in ('', ' spaced '):
        with pytest.raises(ValueError, match='non-empty trimmed'):
            wrap_pydantic_ai_capability(RecordingCapability(id=capability_id))


async def test_pydantic_ai_capability_runs_with_full_lifecycle() -> None:
    source = RecordingCapability(id='recording')

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        assert source.events == ['for_run', 'before_run']

        return ModelResponse(parts=(TextPart('proxied'),))

    agent = await build_agent(FunctionModel(respond), capabilities=(wrap_pydantic_ai_capability(source),))

    assert (await agent.run('Use the capability.', deps=None)).output == 'proxied'
