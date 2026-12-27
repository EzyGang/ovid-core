from dataclasses import replace
from typing import Any, cast

import pytest
from pydantic_ai.models.test import TestModel

from ovid_core import AgentConstructionError, AgentDefinition
from ovid_core.compaction import AgentSummarizer, CompactionCapability, SummaryAgent
from ovid_core.routing import ModelRef
from tests.support.agent_helpers import create_agent_factory


SUMMARIZER = AgentSummarizer(
    agent=cast(SummaryAgent, None), build_prompt=lambda request: 'Summarize.', keep_recent_tokens=1
)


@pytest.mark.parametrize(
    ('options', 'message'),
    [
        ({}, 'exactly one of trigger_ratio and trigger_tokens'),
        ({'trigger_ratio': 0.5, 'trigger_tokens': 100}, 'exactly one of trigger_ratio and trigger_tokens'),
        ({'trigger_ratio': 1.5}, 'greater than 0 and at most 1'),
        ({'trigger_tokens': 100, 'context_window': 1_000}, 'context_window requires trigger_ratio'),
        ({'trigger_tokens': 0}, 'must be positive'),
        (
            {'trigger_tokens': 100, 'keep_tokens': 10, 'keep_messages': 2},
            'at most one of keep_tokens and keep_messages',
        ),
        ({'trigger_tokens': 100, 'keep_messages': -1}, 'must not be negative'),
        ({'trigger_tokens': 100, 'summary_prompt': 'Summarize.'}, 'must contain a {messages} placeholder'),
        ({'trigger_tokens': 100, 'summarizer': SUMMARIZER, 'keep_tokens': 10}, 'an AgentSummarizer replaces'),
    ],
)
def test_capability_rejects_invalid_settings(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CompactionCapability[None](id='compaction', **options)


async def test_agent_construction_rejects_two_compactions_and_an_unresolved_summarizer() -> None:
    factory = create_agent_factory({'primary': TestModel(), 'summary': TestModel()})
    definition = AgentDefinition[None, str](model=ModelRef(name='primary'), deps_type=type(None), output_type=str)
    first = CompactionCapability[None](id='first', trigger_tokens=100)
    second = CompactionCapability[None](id='second', trigger_tokens=100)
    summarized = CompactionCapability[None](id='summarized', trigger_tokens=100, summarizer=ModelRef(name='summary'))
    prepared = await factory.prepare(definition)

    with pytest.raises(AgentConstructionError, match='only one compaction capability'):
        await factory.build(replace(definition, capabilities=(first, second)))
    with pytest.raises(AgentConstructionError, match='must resolve the compaction summarizer'):
        factory.build_prepared(factory.extend_prepared(prepared, (summarized,)))
