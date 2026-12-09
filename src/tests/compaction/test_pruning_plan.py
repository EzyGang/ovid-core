from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import JsonValue

from ovid_core.compaction import (
    ContextPruningCapability,
    InMemoryPrunedResultStore,
    PrunePlan,
    PruneStub,
    apply_prune,
    plan_prune,
)
from ovid_core.messages import (
    AgentMessage,
    AppEntryPart,
    CompactionPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.usage import RequestUsage


NOW = datetime(2026, 12, 9, 12, tzinfo=UTC)
PROMPT = AgentMessage(role='request', parts=(UserPromptPart(content='Go.'),))


def _estimate(message: AgentMessage) -> int:
    return sum(len(str(getattr(part, 'content', ''))) for part in message.parts)


def _settings(
    *,
    trigger_tokens: int = 1_000_000,
    keep_recent_tokens: int = 3_000,
    min_reclaim_tokens: int = 3_000,
    exclude_tools: frozenset[str] = frozenset(),
    stubs: dict[str, PruneStub] | None = None,
) -> ContextPruningCapability[None]:
    return ContextPruningCapability[None](
        id='pruning',
        originals=InMemoryPrunedResultStore(),
        trigger_ratio=None,
        trigger_tokens=trigger_tokens,
        keep_recent_tokens=keep_recent_tokens,
        warm_tail_tokens=2_500,
        min_reclaim_tokens=min_reclaim_tokens,
        exclude_tools=exclude_tools,
        stubs=stubs or {},
    )


def _read(url: str, **window: JsonValue) -> dict[str, JsonValue]:
    return {'url': url, 'scheme': 'file', 'offset': None, 'next_offset': None, 'truncated': False, **window}


def _turn(
    call_id: str,
    size: int,
    *,
    tool: str = 'read',
    metadata: JsonValue = None,
    at: datetime = NOW,
    model: str = 'primary',
    outcome: Literal['success', 'failed', 'denied'] = 'success',
    content_file_digests: tuple[str, ...] | None = None,
) -> tuple[AgentMessage, AgentMessage]:
    call = ToolCallPart(tool_name=tool, arguments={'path': call_id}, tool_call_id=call_id)
    value = ToolReturnPart(
        tool_name=tool,
        content='x' * size,
        tool_call_id=call_id,
        metadata=metadata,
        outcome=outcome,
        content_file_digests=content_file_digests,
    )
    response = AgentMessage(
        role='response', parts=(call,), request_usage=RequestUsage(), timestamp=at, model_name=model
    )
    return response, AgentMessage(role='request', parts=(value,))


def _plan(
    messages: tuple[AgentMessage, ...],
    *,
    manual: bool = False,
    route_changed: bool = False,
    settings: ContextPruningCapability[None] | None = None,
) -> PrunePlan:
    return plan_prune(
        messages,
        now=NOW,
        route_changed=route_changed,
        manual=manual,
        settings=settings or _settings(),
        estimate=_estimate,
    )


def _contents(messages: tuple[AgentMessage, ...]) -> list[JsonValue]:
    return [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def test_a_re_read_inside_the_warm_tail_prunes_the_older_read_with_a_fixed_placeholder() -> None:
    history = (PROMPT, *_turn('c1', 1_000, metadata=_read('a.py')), *_turn('c2', 1_000, metadata=_read('a.py')))

    plan = _plan(history)
    pruned = apply_prune(history, plan)

    assert plan.gate == 'warm_tail'
    assert [(edit.message_index, edit.reason) for edit in plan.edits] == [(2, 'superseded')]
    assert _contents(pruned) == [
        '[Pruned: read result for a.py, about 1000 tokens, replaced by a later read of the same resource. '
        'Read pruned://c1 to get the original output.]',
        'x' * 1_000,
    ]
    part = pruned[2].parts[0]
    assert isinstance(part, ToolReturnPart)
    assert part.metadata == {**_read('a.py'), 'ovid_pruned': {'reason': 'superseded', 'tokens': 1_000}}
    assert (part.outcome, part.tool_call_id) == ('success', 'c1')
    assert pruned[:2] == history[:2]
    assert all(after is before for after, before in zip(pruned[3:], history[3:], strict=True))
    assert plan == _plan(history)
    assert plan.reclaimed_tokens == 1_000 - len(_contents(pruned)[0])
    assert plan.rewritten_tokens == 2_000 - plan.reclaimed_tokens


def test_below_the_trigger_a_deep_re_read_and_an_aged_result_prune_nothing() -> None:
    history = (
        PROMPT,
        *_turn('c1', 1_000, metadata=_read('a.py')),
        *_turn('c2', 3_000, tool='bash'),
        *_turn('c3', 1_000, metadata=_read('a.py')),
    )

    plan = _plan(history)

    assert (plan.edits, plan.gate) == ((), None)
    assert plan.tokens_before == 1_000


def test_above_the_trigger_one_batch_prunes_every_aged_result_and_the_next_request_waits_for_new_reclaim() -> None:
    history = (PROMPT, *_turn('c1', 2_000, tool='bash'), *_turn('c2', 2_000, tool='bash'), *_turn('c3', 2_000))

    plan = _plan(history, settings=_settings(trigger_tokens=1_000))
    pruned = apply_prune(history, plan)
    later = (*pruned, *_turn('c4', 2_000, tool='bash'))

    assert plan.gate == 'pressure'
    assert [edit.message_index for edit in plan.edits] == [2, 4]
    assert (
        _contents(pruned)[0] == '[Pruned: bash result, about 2000 tokens. Read pruned://c1 to get the original output.]'
    )
    assert _plan(later, settings=_settings(trigger_tokens=1_000)).edits == ()
    assert _plan(history, settings=_settings(trigger_tokens=1_000, min_reclaim_tokens=10_000)).edits == ()


def test_a_cold_cache_or_a_route_change_prunes_every_superseded_read_and_aged_results_only_above_the_trigger() -> None:
    old = NOW - timedelta(seconds=5_401)
    history = (
        PROMPT,
        *_turn('c1', 1_000, metadata=_read('a.py')),
        *_turn('c2', 3_000, tool='bash'),
        *_turn('c3', 1_000, metadata=_read('a.py'), at=old),
    )

    cold = _plan(history)
    route = _plan(history, route_changed=True, settings=_settings(trigger_tokens=10))
    usage = AgentMessage(
        role='response', parts=(TextPart(content='ok'),), request_usage=RequestUsage(input_tokens=9_000), timestamp=NOW
    )

    assert (cold.gate, [edit.message_index for edit in cold.edits]) == ('cold_cache', [2])
    assert (route.gate, [edit.message_index for edit in route.edits]) == ('cold_cache', [2, 4])
    assert _plan((*history, usage, PROMPT)).tokens_before == 9_003


def test_manual_prune_ignores_the_trigger_and_keeps_the_tail_and_the_newest_request() -> None:
    history = (PROMPT, *_turn('c1', 2_000, tool='bash'), *_turn('c2', 2_000, tool='bash'), *_turn('c3', 2_000))
    finished = (*history, AgentMessage(role='request', parts=(AppEntryPart(entry_type='mark'),)))

    plan = _plan(finished, manual=True)

    assert (plan.gate, [edit.message_index for edit in plan.edits]) == ('manual', [2, 4])
    assert _plan(history[:3], manual=True).edits == ()


def test_partial_failed_small_marked_excluded_and_compacted_results_follow_the_candidate_rules() -> None:
    def stub(call: ToolCallPart, result: ToolReturnPart) -> str | None:
        return f'{call.arguments} exit' if result.tool_call_id == 's1' else None

    history = (
        PROMPT,
        *_turn('old', 1_000, metadata=_read('a.py')),
        AgentMessage(role='request', parts=(CompactionPart(content='summary'),)),
        *_turn('p1', 1_000, metadata=_read('a.py', offset=1, next_offset=50)),
        *_turn('p2', 1_000, metadata=_read('a.py', offset=50, next_offset=99)),
        *_turn('p3', 1_000, metadata=_read('b.py', truncated=True)),
        *_turn('f1', 1_000, metadata=_read('c.py'), outcome='failed'),
        *_turn('d1', 1_000, metadata=_read('c.py'), outcome='denied'),
        *_turn('m1', 1_000, metadata='text'),
        *_turn('m2', 1_000, metadata={'ovid_pruned': {'reason': 'aged', 'tokens': 9}}),
        *_turn('e1', 1_000, tool='secret'),
        *_turn('f2', 1_000, content_file_digests=('d',)),
        *_turn('n1', 1_000, metadata={'scheme': 'file'}),
        *_turn('s1', 1_000, tool='bash'),
        *_turn('s2', 1_000, tool='bash'),
        *_turn('tiny', 10, tool='bash'),
        *_turn('q1', 1_000, metadata=_read('a.py', offset=1, next_offset=50)),
        *_turn('q2', 1_000, metadata=_read('b.py')),
        *_turn('q3', 1_000, metadata=_read('c.py', offset=2)),
    )
    settings = _settings(keep_recent_tokens=1, exclude_tools=frozenset({'secret'}), stubs={'bash': stub})

    plan = _plan(history, manual=True, settings=settings)
    edits = {
        part.tool_call_id: edit
        for edit in plan.edits
        if isinstance(part := history[edit.message_index].parts[edit.part_index], ToolReturnPart)
    }

    assert sorted(edits) == ['f1', 'n1', 'p1', 'p2', 'p3', 'q1', 'q2', 's1', 's2']
    assert {name for name, edit in edits.items() if edit.reason == 'superseded'} == {'p1', 'p3'}
    assert edits['s1'].placeholder == "[Pruned: {'path': 's1'} exit. Read pruned://s1 to get the original output.]"
    assert edits['s2'].placeholder.startswith('[Pruned: bash result, about 1000 tokens.')
