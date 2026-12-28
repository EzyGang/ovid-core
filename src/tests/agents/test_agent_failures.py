import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any, cast

import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import AgentStreamEvent, ModelMessage, ModelResponse, PartStartEvent
from pydantic_ai.messages import ToolCallPart as PydanticToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

import tests.support.agent_consumer as consumer
from ovid_core import (
    AgentConstructionError,
    AgentDefinition,
    AgentRunError,
    AgentRunPolicy,
    AgentStream,
    AgentTimeoutError,
    AgentUsageLimits,
    ContextWindowError,
    ExtensionCollisionError,
    OvidAgent,
    ProviderError,
    UsageLimitError,
)
from ovid_core.adapters.pydantic_ai._agent_errors import normalize_run_error
from ovid_core.adapters.pydantic_ai._agent_stream import PydanticAIStream
from ovid_core.adapters.pydantic_ai._steering import SteeringCapability
from ovid_core.adapters.pydantic_ai.results import RunTranscript
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.redaction import SecretRedactor
from ovid_core.routing import ModelRef
from ovid_core.runtime import AgentEvent
from ovid_core.usage import UsageTracker
from tests.support.agent_consumer import AddTool, AgentDependencies, ConsumerToolset, RecordingHook, WaitTool
from tests.support.agent_helpers import (
    UnsupportedRuntime,
    create_agent_factory,
    create_structured_test_model,
    fail_request,
)
from tests.support.helpers import CONVERSATION_ID, RUN_ID


@pytest.mark.asyncio
async def test_run_cancellation_timeout_limits_and_failures_are_stable() -> None:
    wait_tool = WaitTool()
    wait_factory = create_agent_factory({'primary': TestModel(call_tools=['wait'])})
    waiting_agent = await wait_factory.build(consumer.build_waiting_definition(tool=wait_tool))
    deps = AgentDependencies(prefix='cancel')
    tracker = UsageTracker()
    task = asyncio.create_task(waiting_agent.run('Wait.', deps=deps, usage_tracker=tracker))
    await deps.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert wait_tool.cancelled is True
    assert tracker.usage.request_count == 1

    timeout_tool = WaitTool()
    timeout_agent = await wait_factory.build(
        consumer.build_waiting_definition(tool=timeout_tool, policy=AgentRunPolicy(timeout_seconds=0.1))
    )
    timeout_deps = AgentDependencies(prefix='timeout')
    timeout_task = asyncio.create_task(timeout_agent.run('Wait.', deps=timeout_deps))
    await timeout_deps.started.wait()
    with pytest.raises(AgentTimeoutError, match='timed out'):
        await timeout_task
    assert timeout_tool.cancelled is True

    limited_factory = create_agent_factory({'primary': create_structured_test_model()})
    limited_agent = await limited_factory.build(
        consumer.build_structured_definition(
            model=ModelRef(name='primary'),
            tool=AddTool(),
            hook=RecordingHook(),
            policy=AgentRunPolicy(limits=AgentUsageLimits(requests=1)),
        )
    )
    with pytest.raises(UsageLimitError, match='Agent usage limit exceeded'):
        await limited_agent.run('Add.', deps=AgentDependencies(prefix='limited'))

    class CountedModel(TestModel):
        async def count_tokens(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> RequestUsage:
            del messages, model_settings, model_request_parameters
            return RequestUsage(input_tokens=2)

    context_agent = await create_agent_factory({'primary': CountedModel()}).build(
        replace(
            consumer.build_text_definition(),
            policy=AgentRunPolicy(
                limits=AgentUsageLimits(per_request_input_tokens=1, count_tokens_before_request=True)
            ),
        )
    )
    with pytest.raises(ContextWindowError, match='Compact the conversation'):
        await context_agent.run('Too large.', deps=AgentDependencies(prefix='context'))

    def raise_context_overflow(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise ModelHTTPError(
            400,
            'overflow',
            {'error': {'code': 'context_length_exceeded', 'message': 'private prompt detail'}},
        )

    overflow_agent = await create_agent_factory(
        {'primary': FunctionModel(raise_context_overflow, model_name='overflow')}
    ).build(consumer.build_text_definition())
    with pytest.raises(ContextWindowError) as context_error:
        await overflow_agent.run('Overflow.', deps=AgentDependencies(prefix='context'))
    assert 'private prompt detail' not in str(context_error.value)

    failing_factory = create_agent_factory({'primary': FunctionModel(fail_request, model_name='failing')})
    failing_agent = await failing_factory.build(consumer.build_waiting_definition(tool=WaitTool()))
    with pytest.raises(ProviderError, match=r'^Provider request failed \(unavailable\)$') as error:
        await failing_agent.run('Fail.', deps=AgentDependencies(prefix='failure'))
    assert 'provider-secret' not in str(error.value)


async def test_a_model_that_the_provider_does_not_offer_is_named_in_the_error() -> None:
    def refuse(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        raise ModelHTTPError(404, 'gpt-nope', {'error': {'message': 'private detail'}})

    factory = create_agent_factory({'primary': FunctionModel(refuse, model_name='gpt-nope')})
    agent = await factory.build(consumer.build_text_definition())

    with pytest.raises(ProviderError) as error:
        await agent.run('Go.', deps=AgentDependencies(prefix='unknown'))

    assert str(error.value) == (
        'Provider request failed (invalid_request, status 404). '
        "Check that the provider offers the model 'gpt-nope' to this account"
    )


@pytest.mark.asyncio
async def test_stream_cancellation_timeout_and_failure_cleanup_are_stable() -> None:
    wait_factory = create_agent_factory({'primary': TestModel(call_tools=['wait'])})
    cancelled_tool = WaitTool()
    cancelled_agent = await wait_factory.build(consumer.build_waiting_definition(tool=cancelled_tool))
    cancelled_deps = AgentDependencies(prefix='stream-cancel')
    stream_tracker = UsageTracker()

    owner = asyncio.create_task(_consume_agent_stream(cancelled_agent, cancelled_deps, stream_tracker))
    await cancelled_deps.started.wait()
    owner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await owner
    assert cancelled_tool.cancelled is True
    assert stream_tracker.usage.request_count == 1

    timeout_tool = WaitTool()
    timeout_agent = await wait_factory.build(
        consumer.build_waiting_definition(tool=timeout_tool, policy=AgentRunPolicy(timeout_seconds=0.1))
    )
    with pytest.raises(AgentTimeoutError, match='timed out'):
        async with timeout_agent.stream('Wait.', deps=AgentDependencies(prefix='stream-timeout')) as stream:
            await _collect(stream)
    assert timeout_tool.cancelled is True

    failing_factory = create_agent_factory({'primary': FunctionModel(fail_request, model_name='failing')})
    failing_agent = await failing_factory.build(consumer.build_waiting_definition(tool=WaitTool()))
    async with failing_agent.stream('Fail.', deps=AgentDependencies(prefix='failure')) as stream:
        assert (await anext(stream)).kind == 'run_started'
        failed = await anext(stream)
        assert failed.kind == 'run_failed'
        assert failed.error_type == 'AgentRunError'
        assert failed.message == 'Agent run failed'
        assert (failed.code, failed.retryable) == ('internal', False)
        with pytest.raises(AgentRunError, match='Agent run failed'):
            await anext(stream)


@pytest.mark.asyncio
async def test_construction_failures_extension_provenance_and_core_only_surface() -> None:
    unsupported_factory = create_agent_factory({'primary': UnsupportedRuntime()})
    with pytest.raises(AgentConstructionError, match='not compatible'):
        await unsupported_factory.build(consumer.build_waiting_definition(tool=WaitTool()))

    factory = create_agent_factory({'primary': TestModel(custom_output_text='done')})
    local_hook = RecordingHook()
    direct_hook = RecordingHook()
    capability = BaseCapability[AgentDependencies](
        id='empty-tools',
        contributions=CapabilityContributions(
            toolsets=(ConsumerToolset(()),),
            hooks=(local_hook,),
        ),
    )
    definition = AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(capability,),
        hooks=(direct_hook,),
    )
    agent = await factory.build(definition)
    assert [item.kind for item in agent.diagnostics.extensions] == ['capability', 'toolset', 'hook', 'hook']

    duplicate_capabilities = AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(BaseCapability(id='same'), BaseCapability(id='same')),
    )
    with pytest.raises(ExtensionCollisionError, match="Duplicate capability ID: 'same'"):
        await factory.build(duplicate_capabilities)

    invalid_definition = AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=cast(type[str], cast(Any, 42)),
    )
    with pytest.raises(AgentConstructionError, match='construction failed'):
        await factory.build(invalid_definition)

    public_values = (value for name, value in vars(consumer).items() if not name.startswith('_'))
    assert all(not getattr(value, '__module__', '').startswith('pydantic_ai') for value in public_values)


def test_error_normalization_preserves_owned_errors_and_rejects_invalid_data() -> None:
    owned = AgentRunError('safe')
    assert normalize_run_error(owned) is owned

    with pytest.raises(ValidationError) as invalid:
        AgentUsageLimits(requests=0)
    assert str(normalize_run_error(invalid.value)) == 'Pydantic AI returned invalid agent data'


async def _stream_multiple_response_parts() -> AsyncIterator[AgentStreamEvent]:
    yield PartStartEvent(index=0, part=PydanticToolCallPart('first', {}, 'call-1'))
    yield PartStartEvent(index=1, part=PydanticToolCallPart('second', {}, 'call-2'))


@pytest.mark.asyncio
async def test_multiple_response_parts_share_one_model_request_event() -> None:
    stream = PydanticAIStream[str](
        events=_stream_multiple_response_parts(),
        run_id=RUN_ID,
        conversation_id=CONVERSATION_ID,
        approvals={},
        transcript=RunTranscript(),
        steering=SteeringCapability[Any](None),
        retries=asyncio.Queue(),
        stream_thinking=True,
        redactor=SecretRedactor(),
    )

    assert [event.kind for event in await _collect(stream)] == ['run_started', 'model_request_started']


async def _collect(stream: AgentStream[str]) -> list[AgentEvent]:
    return [event async for event in stream]


async def _consume_agent_stream(
    agent: OvidAgent[AgentDependencies, str],
    deps: AgentDependencies,
    tracker: UsageTracker | None = None,
) -> None:
    async with agent.stream('Wait.', deps=deps, usage_tracker=tracker) as stream:
        await _collect(stream)
