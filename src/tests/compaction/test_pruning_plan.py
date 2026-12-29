from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import JsonValue

from ovid_core.compaction import PrunePlan, PruneStub, apply_prune, plan_prune
from ovid_core.compaction.planning import _PruneRules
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


def _build_rules(
    *, trigger_ratio: float = 1.0, keep_recent_ratio: float = 0.3, min_reclaim_tokens: int = 3_000
) -> _PruneRules:
    return _PruneRules(
        trigger_ratio=trigger_ratio,
        keep_recent_ratio=keep_recent_ratio,
        warm_tail_tokens=2_500,
        min_reclaim_tokens=min_reclaim_tokens,
    )


def _build_read_arguments(url: str, **window: JsonValue) -> dict[str, JsonValue]:
    return {'url': url, 'scheme': 'file', 'offset': None, 'next_offset': None, 'truncated': False, **window}


def _build_turn(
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
    rules: _PruneRules | None = None,
    stubs: dict[str, PruneStub] | None = None,
) -> PrunePlan:
    return plan_prune(
        messages,
        now=NOW,
        route_changed=route_changed,
        manual=manual,
        context_window=10_000,
        stubs=stubs or {},
        estimate=_estimate,
        rules=rules or _build_rules(),
    )


def _get_contents(messages: tuple[AgentMessage, ...]) -> list[JsonValue]:
    return [part.content for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]


def test_a_re_read_inside_the_warm_tail_prunes_the_older_read_with_a_fixed_placeholder() -> None:
    history = (
        PROMPT,
        *_build_turn('c1', 1_000, metadata=_build_read_arguments('a.py')),
        *_build_turn('c2', 1_000, metadata=_build_read_arguments('a.py')),
    )

    plan = _plan(history)
    pruned = apply_prune(history, plan)

    assert plan.gate == 'warm_tail'
    assert [(edit.message_index, edit.reason) for edit in plan.edits] == [(2, 'superseded')]
    assert _get_contents(pruned) == [
        '[Pruned: read result for a.py, about 1000 tokens, replaced by a later read of the same resource. '
        'Read pruned://c1 to get the original output.]',
        'x' * 1_000,
    ]
    part = pruned[2].parts[0]
    assert isinstance(part, ToolReturnPart)
    assert part.metadata == {**_build_read_arguments('a.py'), 'ovid_pruned': {'reason': 'superseded', 'tokens': 1_000}}
    assert (part.outcome, part.tool_call_id) == ('success', 'c1')
    assert pruned[:2] == history[:2]
    assert all(after is before for after, before in zip(pruned[3:], history[3:], strict=True))
    assert plan == _plan(history)
    assert plan.reclaimed_tokens == 1_000 - len(_get_contents(pruned)[0])
    assert plan.rewritten_tokens == 2_000 - plan.reclaimed_tokens


def test_below_the_trigger_a_deep_re_read_and_an_aged_result_prune_nothing() -> None:
    history = (
        PROMPT,
        *_build_turn('c1', 1_000, metadata=_build_read_arguments('a.py')),
        *_build_turn('c2', 3_000, tool='bash'),
        *_build_turn('c3', 1_000, metadata=_build_read_arguments('a.py')),
    )

    plan = _plan(history)

    assert (plan.edits, plan.gate) == ((), None)
    assert plan.tokens_before == 1_000


def test_above_the_trigger_one_batch_prunes_every_aged_result_and_the_next_request_waits_for_new_reclaim() -> None:
    history = (
        PROMPT,
        *_build_turn('c1', 2_000, tool='bash'),
        *_build_turn('c2', 2_000, tool='bash'),
        *_build_turn('c3', 2_000),
    )

    plan = _plan(history, rules=_build_rules(trigger_ratio=0.1))
    pruned = apply_prune(history, plan)
    later = (*pruned, *_build_turn('c4', 2_000, tool='bash'))

    assert plan.gate == 'pressure'
    assert [edit.message_index for edit in plan.edits] == [2, 4]
    assert (
        _get_contents(pruned)[0]
        == '[Pruned: bash result, about 2000 tokens. Read pruned://c1 to get the original output.]'
    )
    assert _plan(later, rules=_build_rules(trigger_ratio=0.1)).edits == ()
    assert _plan(history, rules=_build_rules(trigger_ratio=0.1, min_reclaim_tokens=10_000)).edits == ()


def test_results_of_parallel_calls_reclaim_as_much_as_results_in_separate_messages() -> None:
    turns = [_build_turn(call_id, 2_000, tool='bash') for call_id in ('c1', 'c2')]
    calls, results = zip(*turns, strict=True)
    parallel = tuple(
        messages[0].model_copy(update={'parts': tuple(part for message in messages for part in message.parts)})
        for messages in (calls, results)
    )
    newest = _build_turn('c3', 2_000)
    rules = _build_rules(trigger_ratio=0.1)

    separate = _plan((PROMPT, *turns[0], *turns[1], *newest), rules=rules)
    together = _plan((PROMPT, *parallel, *newest), rules=rules)

    assert (together.gate, len(together.edits)) == ('pressure', 2)
    assert together.reclaimed_tokens == separate.reclaimed_tokens > 3_000


def test_a_cold_cache_or_a_route_change_prunes_every_superseded_read_and_aged_results_only_above_the_trigger() -> None:
    def build_history(age: int) -> tuple[AgentMessage, ...]:
        return (
            PROMPT,
            *_build_turn('c1', 1_000, metadata=_build_read_arguments('a.py')),
            *_build_turn('c2', 3_000, tool='bash'),
            *_build_turn('c3', 1_000, metadata=_build_read_arguments('a.py'), at=NOW - timedelta(seconds=age)),
        )

    history = build_history(301)
    cold = _plan(history)
    route = _plan(history, route_changed=True, rules=_build_rules(trigger_ratio=0.001))
    usage = AgentMessage(
        role='response', parts=(TextPart(content='ok'),), request_usage=RequestUsage(input_tokens=9_000), timestamp=NOW
    )

    assert (cold.gate, [edit.message_index for edit in cold.edits]) == ('cold_cache', [2])
    assert (route.gate, [edit.message_index for edit in route.edits]) == ('cold_cache', [2, 4])
    assert _plan((*history, usage, PROMPT)).tokens_before == 9_003
    assert _plan(build_history(299)).edits == ()


def test_a_later_successful_change_of_the_same_file_supersedes_a_file_read_on_a_cold_cache() -> None:
    def plan_after(change: JsonValue, outcome: Literal['success', 'failed'] = 'success') -> list[str | None]:
        read = {**_build_read_arguments('file:///w/a.py'), 'resource': {'path': 'a.py'}}
        old = NOW - timedelta(seconds=301)
        edit = _build_turn('c2', 100, tool='edit', metadata={'changes': [change]}, at=old, outcome=outcome)
        plan = _plan((PROMPT, *_build_turn('c1', 1_000, metadata=read), *edit, PROMPT))
        return [plan.gate, *(f'{edit.reason} {edit.placeholder}' for edit in plan.edits)]

    pruned = [
        'cold_cache',
        'superseded [Pruned: read result for file:///w/a.py, about 1000 tokens, replaced by a later change of the same'
        ' file. Read pruned://c1 to get the original output.]',
    ]

    assert plan_after({'path': 'a.py', 'destination': None}) == pruned
    assert plan_after({'path': 'b.py', 'destination': 'a.py'}) == pruned
    assert plan_after({'path': 'a.py'}, outcome='failed') == [None]
    assert plan_after({'path': 'b.py', 'destination': None}) == [None]
    assert plan_after('a.py') == [None]


def test_manual_prune_ignores_the_trigger_and_keeps_the_tail_and_the_newest_request() -> None:
    history = (
        PROMPT,
        *_build_turn('c1', 2_000, tool='bash'),
        *_build_turn('c2', 2_000, tool='bash'),
        *_build_turn('c3', 2_000),
    )
    finished = (*history, AgentMessage(role='request', parts=(AppEntryPart(entry_type='mark'),)))

    plan = _plan(finished, manual=True)

    assert (plan.gate, [edit.message_index for edit in plan.edits]) == ('manual', [2, 4])
    assert _plan(history[:3], manual=True).edits == ()


def test_partial_failed_small_marked_excluded_and_compacted_results_follow_the_candidate_rules() -> None:
    def summarize_call(call: ToolCallPart, result: ToolReturnPart) -> str | None:
        return f'{call.arguments} exit' if result.tool_call_id == 's1' else None

    history = (
        PROMPT,
        *_build_turn('old', 1_000, metadata=_build_read_arguments('a.py')),
        AgentMessage(role='request', parts=(CompactionPart(content='summary'),)),
        *_build_turn('p1', 1_000, metadata=_build_read_arguments('a.py', offset=1, next_offset=50)),
        *_build_turn('p2', 1_000, metadata=_build_read_arguments('a.py', offset=50, next_offset=99)),
        *_build_turn('p3', 1_000, metadata=_build_read_arguments('b.py', truncated=True)),
        *_build_turn('f1', 1_000, metadata=_build_read_arguments('c.py'), outcome='failed'),
        *_build_turn('d1', 1_000, metadata=_build_read_arguments('c.py'), outcome='denied'),
        *_build_turn('m1', 1_000, metadata='text'),
        *_build_turn('m2', 1_000, metadata={'ovid_pruned': {'reason': 'aged', 'tokens': 9}}),
        *_build_turn('f2', 1_000, content_file_digests=('d',)),
        *_build_turn('n1', 1_000, metadata={'scheme': 'file'}),
        *_build_turn('s1', 1_000, tool='bash'),
        *_build_turn('s2', 1_000, tool='bash'),
        *_build_turn('tiny', 10, tool='bash'),
        *_build_turn('q1', 1_000, metadata=_build_read_arguments('a.py', offset=1, next_offset=50)),
        *_build_turn('q2', 1_000, metadata=_build_read_arguments('b.py')),
        *_build_turn('q3', 1_000, metadata=_build_read_arguments('c.py', offset=2)),
    )
    stubs = {'bash': summarize_call}

    plan = _plan(history, manual=True, rules=_build_rules(keep_recent_ratio=0.0001), stubs=stubs)
    edits = {
        part.tool_call_id: edit
        for edit in plan.edits
        if isinstance(part := history[edit.message_index].parts[edit.part_index], ToolReturnPart)
    }

    assert sorted(edits) == ['f1', 'n1', 'p1', 'p2', 'p3', 'q1', 'q2', 's1', 's2']
    assert {name for name, edit in edits.items() if edit.reason == 'superseded'} == {'p1', 'p3'}
    assert edits['s1'].placeholder == "[Pruned: {'path': 's1'} exit. Read pruned://s1 to get the original output.]"
    assert edits['s2'].placeholder.startswith('[Pruned: bash result, about 1000 tokens.')
