from pytest_mock import MockerFixture

from ovid_core.agents import AgentDefinition, AgentFactory
from ovid_core.compaction import (
    SUMMARY_INSTRUCTIONS,
    AgentSummarizer,
    CompactionCapability,
    SummaryRequest,
    build_summary_prompt,
)
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import SystemPromptPart, UserPromptPart
from ovid_core.observability import ObservabilityConfig
from ovid_core.policy import AgentRunPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.routing import ModelRef
from ovid_core.runtime import RunResult
from ovid_core.testing import ScriptedModel
from ovid_core.text_agent import build_text_agent
from tests.support.summary_consumer import build_exchanges


MODEL = ModelConfig(provider='test', model='small', settings={'max_tokens': 100})


async def test_text_agent_runs_the_small_task_with_its_own_model_and_policy(mocker: MockerFixture) -> None:
    model = ScriptedModel('Trip to Oslo, private-value')
    build = mocker.spy(model, 'build')

    agent = await build_text_agent(
        'title',
        model=MODEL,
        instructions='Write a title.',
        model_factory=model,
        policy=AgentRunPolicy(timeout_seconds=60),
        observability=ObservabilityConfig(enabled=False),
        redactor=SecretRedactor((('key', 'private-value'),)),
    )
    result = await agent.run('I travel to Oslo.', deps=None)

    assert isinstance(result, RunResult)
    assert result.output == 'Trip to Oslo, [secret: key]'
    build.assert_awaited_once_with(model_id='title', config=MODEL)
    assert agent.diagnostics.policy.timeout_seconds == 60
    assert not agent.diagnostics.observability.enabled


async def test_summarizer_without_a_prompt_function_writes_a_structured_summary() -> None:
    model = ScriptedModel('New summary.')
    summary_agent = await build_text_agent('summary', model=MODEL, instructions='Summarize.', model_factory=model)
    config = OvidConfig(models={'main': MODEL})
    agent = await AgentFactory(config=config, model_factory=ScriptedModel()).build(
        AgentDefinition[None, str](
            model=ModelRef(name='main'),
            deps_type=type(None),
            output_type=str,
            capabilities=(
                CompactionCapability[None](
                    id='compaction',
                    summarizer=AgentSummarizer(agent=summary_agent, keep_recent_tokens=100),
                    trigger_tokens=1_000,
                    context_window=1_200,
                ),
            ),
        )
    )

    result = await agent.compact(build_exchanges(3), instructions=' Keep the errors. ')

    assert result.compacted
    [prompt] = [
        str(part.content)
        for message in model.requests[0]
        for part in message.parts
        if isinstance(part, UserPromptPart | SystemPromptPart)
    ]
    assert prompt.startswith('<conversation>\n[User]: q00 ')
    assert prompt.endswith(f'</conversation>\n\n{SUMMARY_INSTRUCTIONS}\n\nAdditional focus: Keep the errors.')


def test_default_summary_prompt_updates_the_previous_summary() -> None:
    prompt = build_summary_prompt(SummaryRequest(messages=build_exchanges(1), previous='old summary'))

    assert '</conversation>\n\n<previous-summary>\nold summary\n</previous-summary>\n\nUpdate the previous' in prompt
    assert 'Additional focus' not in prompt
