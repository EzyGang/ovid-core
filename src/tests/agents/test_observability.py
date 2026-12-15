import asyncio
import logging
from importlib.metadata import version
from typing import Literal

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition, AgentRunError, ObservabilityConfig
from ovid_core.routing import ModelRef
from tests.support.agent_helpers import create_agent_factory, fail_request
from tests.support.helpers import CONVERSATION_ID, RUN_ID


_PROMPT = 'Summarize the private roadmap.'


def _build_definition(observability: ObservabilityConfig) -> AgentDefinition[None, str]:
    return AgentDefinition(
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        observability=observability,
    )


def _create_tracer_provider(exporter: InMemorySpanExporter) -> TracerProvider:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    return provider


async def test_default_observability_traces_runs_without_content_when_a_tracer_provider_exists(
    mocker: MockerFixture,
) -> None:
    exporter = InMemorySpanExporter()
    mocker.patch.object(trace, '_TRACER_PROVIDER', _create_tracer_provider(exporter))
    agent = await create_agent_factory({'primary': TestModel(custom_output_text='done')}).build(
        _build_definition(ObservabilityConfig(attributes={'ovid.agent.id': 'writer'}))
    )

    async with agent.stream(_PROMPT, deps=None) as stream:
        async for _event in stream:
            pass

    spans = exporter.get_finished_spans()
    attributes = [dict(span.attributes or {}) for span in spans]
    (run,) = [values for values in attributes if values.get('gen_ai.operation.name') == 'invoke_agent']
    assert len(spans) > 1
    assert (run['ovid.agent.id'], run['ovid.core.version']) == ('writer', version('ovid-core'))
    assert not any(_PROMPT in str(value) for values in attributes for value in values.values())


@pytest.mark.parametrize(('enabled', 'provider_at_build'), [('auto', False), (False, True)])
async def test_observability_records_no_spans_when_tracing_is_off(
    mocker: MockerFixture,
    enabled: bool | Literal['auto'],
    provider_at_build: bool,
) -> None:
    exporter = InMemorySpanExporter()
    provider = _create_tracer_provider(exporter)
    if provider_at_build:
        mocker.patch.object(trace, '_TRACER_PROVIDER', provider)
    agent = await create_agent_factory({'primary': TestModel(custom_output_text='done')}).build(
        _build_definition(ObservabilityConfig(enabled=enabled))
    )
    mocker.patch.object(trace, '_TRACER_PROVIDER', provider)

    result = await agent.run(_PROMPT, deps=None)

    assert result.output == 'done'
    assert exporter.get_finished_spans() == ()


async def test_runs_log_ids_and_outcome_without_content(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger='ovid_core')
    ids = f'run_id={RUN_ID} conversation_id={CONVERSATION_ID}'
    working = await create_agent_factory({'primary': TestModel(custom_output_text='done')}).build(
        _build_definition(ObservabilityConfig())
    )
    failing = await create_agent_factory({'primary': FunctionModel(fail_request, model_name='failing')}).build(
        _build_definition(ObservabilityConfig())
    )

    await working.run(_PROMPT, deps=None, run_id=RUN_ID, conversation_id=CONVERSATION_ID)
    with pytest.raises(AgentRunError):
        async with failing.stream(_PROMPT, deps=None, run_id=RUN_ID, conversation_id=CONVERSATION_ID) as stream:
            async for _event in stream:
                pass

    assert [(record.levelname, record.getMessage()) for record in caplog.records if record.name == 'ovid_core'] == [
        ('INFO', f'Agent run started: {ids}'),
        ('INFO', f'Agent run ended: {ids}'),
        ('INFO', f'Agent run started: {ids}'),
        ('WARNING', f'Agent run failed: {ids} error_type=AgentRunError'),
    ]


async def test_a_cancelled_run_logs_a_cancellation_and_no_failure(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger='ovid_core')
    ids = f'run_id={RUN_ID} conversation_id={CONVERSATION_ID}'
    requested = asyncio.Event()

    async def wait_request(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        del messages, info
        requested.set()
        return await asyncio.get_running_loop().create_future()

    agent = await create_agent_factory({'primary': FunctionModel(wait_request, model_name='waiting')}).build(
        _build_definition(ObservabilityConfig())
    )
    run = asyncio.create_task(agent.run(_PROMPT, deps=None, run_id=RUN_ID, conversation_id=CONVERSATION_ID))
    await requested.wait()
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert [(record.levelname, record.getMessage()) for record in caplog.records if record.name == 'ovid_core'] == [
        ('INFO', f'Agent run started: {ids}'),
        ('INFO', f'Agent run cancelled: {ids}'),
    ]
