from typing import Any

import pytest

from ovid_core.compaction import (
    ContextPruningCapability,
    InMemoryPrunedResultStore,
    PrunedResult,
    PrunedResultSchemeHandler,
)
from ovid_core.messages import AgentMessage, ToolReturnPart
from ovid_core.messages.models import same_committed_message
from ovid_core.read import ResourceLimits, ResourceReadError, ResourceRequest
from tests.support.resource_consumer import read_context


@pytest.mark.parametrize(
    ('values', 'message'),
    [
        ({'trigger_tokens': 10}, 'exactly one of trigger_ratio and trigger_tokens'),
        ({'trigger_ratio': None}, 'exactly one of trigger_ratio and trigger_tokens'),
        ({'trigger_ratio': 1.5}, 'greater than 0 and at most 1'),
        ({'trigger_ratio': None, 'trigger_tokens': 10, 'context_window': 100}, 'context_window requires trigger_ratio'),
        ({'keep_recent_tokens': 0}, 'must be positive'),
        ({'cold_after_seconds': 0}, 'must be positive'),
    ],
)
def test_capability_rejects_invalid_values(values: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore(), **values)


async def test_the_store_keeps_the_first_original_and_the_scheme_returns_it_as_text_or_json() -> None:
    store = InMemoryPrunedResultStore()
    capability = ContextPruningCapability[None](id='pruning', originals=store)
    handler = capability.contributions.resource_schemes[0]
    context = read_context()
    conversation_id = context.run.conversation_id
    assert isinstance(handler, PrunedResultSchemeHandler)

    await store.put(conversation_id, PrunedResult(tool_call_id='c1', tool_name='read', content='first'))
    await store.put(conversation_id, PrunedResult(tool_call_id='c1', tool_name='read', content='second'))
    await store.put(conversation_id, PrunedResult(tool_call_id='c2', tool_name='bash', content={'lines': [1, 2]}))
    text = await handler.resolve('pruned://c1', ResourceRequest(), ResourceLimits(), context)
    data = await handler.resolve('pruned://c2', ResourceRequest(), ResourceLimits(), context)

    assert (text.text, text.content_type, text.offset) == ('first', 'text/plain', None)
    assert (data.text, data.content_type) == ('{\n  "lines": [\n    1,\n    2\n  ]\n}', 'application/json')
    assert (handler.scheme, handler.spec.backing, handler.spec.selectors, handler.spec.immutable) == (
        'pruned',
        'virtual',
        'lines',
        True,
    )
    assert handler.prompt_doc() == 'reads the original output of a tool result that Ovid pruned from the context.'
    assert capability.descriptor(source='caller').resource_schemes == ('pruned',)
    with pytest.raises(ResourceReadError, match='No pruned tool result c9 in this conversation.') as error:
        await handler.resolve('pruned://c9', ResourceRequest(), ResourceLimits(), context)
    assert error.value.kind == 'not_found'


def test_a_pruned_copy_is_the_same_committed_message_and_other_changes_are_not() -> None:
    original = ToolReturnPart(tool_name='read', content='text', tool_call_id='c1', metadata={'url': 'a.py'})
    pruned = original.model_copy(update={'content': '[Pruned]', 'metadata': {'ovid_pruned': {'reason': 'aged'}}})
    other = original.model_copy(update={'content': 'changed'})
    message = AgentMessage(role='request', parts=(original,))

    assert same_committed_message(message, AgentMessage(role='request', parts=(pruned,)))
    assert same_committed_message(AgentMessage(role='request', parts=(pruned,)), message)
    assert not same_committed_message(message, AgentMessage(role='request', parts=(other,)))
    assert not same_committed_message(
        message, AgentMessage(role='request', parts=(pruned.model_copy(update={'tool_call_id': 'c2'}),))
    )
    assert not same_committed_message(message, AgentMessage(role='request', parts=(original, pruned)))
    assert not same_committed_message(message, message.model_copy(update={'instructions': 'new'}))
