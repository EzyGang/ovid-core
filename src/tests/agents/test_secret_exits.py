import json
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from pydantic_ai.exceptions import ModelRetry, SkipToolExecution, ToolFailed
from pydantic_ai.messages import ModelResponse
from pydantic_ai.messages import TextPart as PydanticTextPart
from pydantic_ai.models.function import DeltaThinkingPart, FunctionModel

from ovid_core import AgentDefinition, AgentRetryPolicy, AgentRunPolicy
from ovid_core.artifacts import FileArtifactStore
from ovid_core.capabilities import (
    CodeModeCapabilityConfig,
    OutputLimitBand,
    ProviderCapability,
    ToolOutputLimitsCapability,
)
from ovid_core.errors import AgentRunError, ToolExecutionError
from ovid_core.hooks import Deny
from ovid_core.messages import TextPart
from ovid_core.redaction import SecretRedactor
from ovid_core.routing import ModelRef
from ovid_core.runtime import RunFailedEvent, RunResult, TextDeltaEvent, ToolCallEvent
from ovid_core.runtime.events import ThinkingDeltaEvent
from tests.support.agent_helpers import create_agent_factory
from tests.support.hook_consumer import DecisionHook
from tests.support.leak_consumer import LABEL, SECRET, LeakRun, LeakyHook, build_upstream_tool


@pytest.mark.parametrize('how', ('key', 'execution', 'retry', 'crash', 'cut', 'events'))
async def test_an_ovid_tool_gives_no_secret_to_the_model_the_events_and_the_history(how: str) -> None:
    run = await LeakRun().run(how)

    assert 'sk-live' not in run.exits
    assert LABEL in run.exits


@pytest.mark.parametrize(
    'failure',
    (ModelRetry(f'Bad {SECRET}'), ToolFailed(f'Bad {SECRET}'), SkipToolExecution(f'Skipped {SECRET}')),
    ids=('retry', 'failed', 'skipped'),
)
async def test_an_upstream_tool_gives_no_secret_in_a_failure(failure: Exception) -> None:
    def lookup() -> str:
        raise failure

    run = await LeakRun(tool='lookup').run(capabilities=(build_upstream_tool(lookup),), arguments={})

    assert 'sk-live' not in run.exits
    assert LABEL in run.exits


async def test_a_validation_error_in_an_upstream_tool_gives_no_secret() -> None:
    def lookup() -> str:
        return str(TypeAdapter(int).validate_python(SECRET))

    run = await LeakRun(tool='lookup').run(capabilities=(build_upstream_tool(lookup),), arguments={})

    assert 'sk-live' not in run.exits
    assert LABEL in run.exits


async def test_a_failure_that_ends_the_run_shows_no_secret_and_keeps_its_type() -> None:
    run = LeakRun()

    with pytest.raises(ToolExecutionError, match=r'^No access with \[secret: key\]$'):
        await run.run('execution', policy=AgentRunPolicy(retries=AgentRetryPolicy(tool_failures='raise')))

    failed = run.events[-1]
    assert isinstance(failed, RunFailedEvent)
    assert (failed.error_type, failed.message) == ('ToolExecutionError', f'No access with {LABEL}')


async def test_an_ovid_error_in_an_upstream_tool_ends_the_run_without_the_secret() -> None:
    def lookup() -> str:
        raise ToolExecutionError(f'Lost {SECRET}')

    run = LeakRun(tool='lookup')

    with pytest.raises(ToolExecutionError, match=r'^Lost \[secret: key\]$'):
        await run.run(capabilities=(build_upstream_tool(lookup),), arguments={})

    assert 'sk-live' not in run.exits


async def test_an_output_limit_cuts_and_saves_only_the_redacted_text(tmp_path: Path) -> None:
    limits = ToolOutputLimitsCapability[None](
        bands=(OutputLimitBand(over=300, action='spill', preview_chars=200),),
        artifacts=FileArtifactStore(tmp_path, keep_for=timedelta(days=1)),
    )

    run = await LeakRun().run('long', capabilities=(limits,))

    [artifact] = tmp_path.glob('*/*.txt')
    assert 'sk-live' not in run.exits
    assert artifact.read_text() == f'{"x" * 90}{LABEL}{"y" * 400}'


@pytest.mark.parametrize(('how', 'content'), (('key', f'Hook {LABEL}'), ('execution', f'Recovered {LABEL}')))
async def test_a_hook_sees_redacted_texts_and_cannot_add_a_secret(how: str, content: str) -> None:
    hook = LeakyHook()

    run = await LeakRun().run(how, hooks=(hook,))

    assert 'sk-live' not in run.exits + str(hook.seen)
    assert LABEL in str(hook.seen)
    assert content in run.exits


async def test_a_denial_shows_no_secret() -> None:
    run = await LeakRun().run(hooks=(DecisionHook[None](Deny(message=f'Never use {SECRET}')),))

    assert 'sk-live' not in run.exits
    assert f'Never use {LABEL}' in run.exits


@pytest.mark.parametrize(
    'script',
    (
        "leak(how='crash')",
        "try:\n    leak(how='crash')\nexcept Exception as error:\n    print(error)",
        f"leak(how='key', text='{'x' * 1_985}' + 'sk-live-' + '0123456789')",
    ),
    ids=('uncaught', 'caught', 'arguments'),
)
async def test_a_script_gives_no_secret_to_the_model_the_events_and_its_call_records(script: str) -> None:
    capability = ProviderCapability[None](id='code_mode', config=CodeModeCapabilityConfig(tools='no_approval'))

    run = await LeakRun(tool='run_code').run(capabilities=(capability,), arguments={'code': script})

    assert 'code_mode.call' in run.exits
    assert 'sk-live-0' not in run.exits
    assert 'x[secret: key]' in run.exits or f'Bad header {LABEL}' in run.exits


async def test_a_script_shows_no_secret_of_an_upstream_tool_that_fails() -> None:
    def lookup() -> str:
        raise ToolFailed(f'Bad {SECRET}')

    code_mode = ProviderCapability[None](id='code_mode', config=CodeModeCapabilityConfig(tools='no_approval'))

    run = await LeakRun(tool='run_code').run(
        capabilities=(build_upstream_tool(lookup), code_mode), arguments={'code': 'lookup()'}
    )

    assert f'Bad {LABEL}' in run.exits
    assert 'sk-live' not in run.exits


async def test_the_text_of_the_model_shows_no_secret_and_its_history_keeps_the_text() -> None:
    thinking = ({0: DeltaThinkingPart(content='Use sk-li')}, {0: DeltaThinkingPart(content='ve-0123456789')})

    run = await LeakRun(*thinking, 'It is sk-', 'live-01234', '56789, a key').run()

    assert run.result is not None
    assert run.result.output == f'It is {LABEL}, a key'
    assert run.get_text(TextDeltaEvent) == f'It is {LABEL}, a key'
    assert run.get_text(ThinkingDeltaEvent) == f'Use {LABEL}'
    assert [event.sequence for event in run.events] == list(range(len(run.events)))
    assert TextPart(content=f'It is {SECRET}, a key') in run.result.messages[-1].parts


async def test_the_held_end_of_a_text_arrives_when_the_text_ends_or_fails() -> None:
    failed = LeakRun('Use sk-', tool=None, failure=ValueError('lost'))

    ended = await LeakRun('Use sk-', tool=None).run()
    with pytest.raises(AgentRunError):
        await failed.run()

    assert ended.get_text(TextDeltaEvent) == failed.get_text(TextDeltaEvent) == 'Use sk-'
    assert isinstance(failed.events[-1], RunFailedEvent)


async def test_a_call_runs_with_the_exact_arguments_and_its_event_shows_the_label() -> None:
    received: list[str] = []

    def send(text: str) -> str:
        received.append(text)
        return 'sent'

    run = await LeakRun(tool='send').run(capabilities=(build_upstream_tool(send),), arguments={'text': SECRET})

    [call] = [event for event in run.events if isinstance(event, ToolCallEvent)]
    assert received == [SECRET]
    assert call.arguments == json.dumps({'text': LABEL})
    assert SECRET in str(run.requests[-1])


async def test_a_run_without_a_stream_gives_the_redacted_output() -> None:
    model = FunctionModel(lambda messages, info: ModelResponse(parts=[PydanticTextPart(f'It is {SECRET}')]))
    definition = AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        redactor=SecretRedactor((('key', SECRET),)),
    )
    agent = await create_agent_factory({'primary': model}).build(definition)

    result = await agent.run('Go.', deps=None)

    assert isinstance(result, RunResult)
    assert result.output == f'It is {LABEL}'
    assert result.messages[-1].parts == (TextPart(content=f'It is {SECRET}'),)
