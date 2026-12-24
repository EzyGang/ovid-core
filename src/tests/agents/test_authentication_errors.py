from collections.abc import AsyncIterator
from traceback import format_exception

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

import tests.support.agent_consumer as consumer
from ovid_core.codex.tokens import CODEX_ERRORS
from ovid_core.errors import AuthenticationError, CredentialError, ErrorCode, OvidCoreError, ProviderError
from ovid_core.runtime.events import AgentEvent
from tests.support.agent_consumer import AgentDependencies, WaitTool
from tests.support.agent_helpers import create_agent_factory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('failure', 'expected_type', 'code'),
    [
        (ModelHTTPError(403, 'model', {'error': 'provider-secret'}), AuthenticationError, ErrorCode.PROVIDER_AUTH),
        (CredentialError('credential-secret'), CredentialError, ErrorCode.PROVIDER_AUTH),
        (CODEX_ERRORS.build_refresh_error(), ProviderError, ErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
async def test_authentication_failure_is_redacted_in_run_and_stream(
    failure: Exception,
    expected_type: type[OvidCoreError],
    code: ErrorCode,
) -> None:
    async def request(_: list[ModelMessage], __: AgentInfo) -> ModelResponse:
        raise failure

    async def stream_rejection(_: list[ModelMessage], __: AgentInfo) -> AsyncIterator[str]:
        yield 'Started'
        raise failure

    factory = create_agent_factory(
        {'primary': FunctionModel(request, stream_function=stream_rejection, model_name='rejected')}
    )
    agent = await factory.build(consumer.build_waiting_definition(tool=WaitTool()))
    with pytest.raises(expected_type) as captured:
        await agent.run('Run.', deps=AgentDependencies(prefix='failure'))
    assert '-secret' not in ''.join(format_exception(captured.value))
    events: list[AgentEvent] = []
    with pytest.raises(expected_type) as streamed:
        async with agent.stream('Run.', deps=AgentDependencies(prefix='failure')) as stream:
            async for event in stream:
                events.append(event)
    failed = events[-1]
    assert failed.kind == 'run_failed'
    assert (failed.error_type, failed.code) == (expected_type.__name__, code)
    assert '-secret' not in failed.message
    assert '-secret' not in ''.join(format_exception(streamed.value))
