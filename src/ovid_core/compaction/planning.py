from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate
from typing import Literal

from pydantic import JsonValue, NonNegativeInt

from ovid_core.compaction.pruning import PruneGate, PruneStub
from ovid_core.messages.models import AgentMessage, OpaqueRequestPart, ToolCallPart, ToolReturnPart
from ovid_core.models import BaseModel


type PruneReason = Literal['superseded', 'aged']
type TokenEstimate = Callable[[AgentMessage], int]


class PruneEdit(BaseModel):
    message_index: NonNegativeInt
    part_index: NonNegativeInt
    reason: PruneReason
    tokens: NonNegativeInt
    placeholder: str
    metadata: JsonValue


class PrunePlan(BaseModel):
    edits: tuple[PruneEdit, ...] = ()
    gate: PruneGate | None = None
    tokens_before: NonNegativeInt
    reclaimed_tokens: NonNegativeInt = 0
    rewritten_tokens: NonNegativeInt = 0


@dataclass(frozen=True, slots=True)
class _PruneRules:
    """The fixed pruning rules. The two ratios are fractions of the context window of the request model."""

    trigger_ratio: float = 0.5
    keep_recent_ratio: float = 0.2
    warm_tail_tokens: int = 8_000
    min_reclaim_tokens: int = 16_000
    min_result_tokens: int = 500


type _Candidate = tuple[int, int, ToolReturnPart, int]


def plan_prune(
    messages: Sequence[AgentMessage],
    *,
    now: datetime,
    route_changed: bool,
    manual: bool,
    context_window: int,
    stubs: Mapping[str, PruneStub],
    estimate: TokenEstimate,
    rules: _PruneRules = _PruneRules(),
    cache_lifetime_seconds: float = 300.0,
) -> PrunePlan:
    """Select the tool results to prune with the first gate that applies: manual, cold cache, pressure, warm tail.

    The planner reads only the messages from the newest compaction to the end.
    It never changes the newest request message, because the model has not read its results.
    The estimate of a message adds the input tokens of the last response to the estimates of the later messages.
    """
    sizes = [estimate(message) for message in messages]
    totals = [*list(accumulate(reversed(sizes)))[::-1], 0]
    candidates = _find_candidates(messages, rules.min_result_tokens, estimate)
    superseded = [candidate for candidate in candidates if _find_supersede(candidate, messages) is not None]
    keep_recent = int(rules.keep_recent_ratio * context_window)
    tail = next(index for index, total in enumerate(totals) if total <= keep_recent)
    aged = [candidate for candidate in candidates if candidate[0] < tail and candidate not in superseded]
    gate, above, tokens = _select_gate(
        messages,
        totals,
        now=now,
        route_changed=route_changed,
        manual=manual,
        context_window=context_window,
        cache_lifetime_seconds=cache_lifetime_seconds,
        rules=rules,
    )

    chosen = [*superseded, *aged] if manual or above else superseded
    if gate == 'warm_tail':
        chosen = [candidate for candidate in superseded if totals[candidate[0] + 1] <= rules.warm_tail_tokens]
    edits = tuple(_build_edit(candidate, candidate in superseded, messages, stubs) for candidate in sorted(chosen))
    reclaimed = sum(edit.tokens - estimate(_prune_message(messages[edit.message_index], (edit,))) for edit in edits)
    if not edits or (gate == 'pressure' and reclaimed < rules.min_reclaim_tokens):
        return PrunePlan(tokens_before=tokens)

    first = edits[0].message_index
    return PrunePlan(
        edits=edits,
        gate=gate,
        tokens_before=tokens,
        reclaimed_tokens=max(reclaimed, 0),
        rewritten_tokens=max(totals[first] - reclaimed, 0),
    )


def _select_gate(
    messages: Sequence[AgentMessage],
    totals: Sequence[int],
    *,
    now: datetime,
    route_changed: bool,
    manual: bool,
    context_window: int,
    cache_lifetime_seconds: float,
    rules: _PruneRules,
) -> tuple[PruneGate, bool, int]:
    """Return the gate, whether the history estimate reaches the trigger, and the history estimate."""
    last = next((index for index in reversed(range(len(messages))) if messages[index].role == 'response'), None)
    usage = messages[last].request_usage if last is not None else None
    tokens = totals[0] if last is None or usage is None else usage.input_tokens + usage.output_tokens + totals[last + 1]
    above = tokens >= int(rules.trigger_ratio * context_window)
    timestamp = messages[last].timestamp if last is not None else None
    cold = route_changed or (timestamp is not None and (now - timestamp).total_seconds() > cache_lifetime_seconds)

    gate: PruneGate = 'manual' if manual else 'cold_cache' if cold else 'pressure' if above else 'warm_tail'
    return gate, above, tokens


def apply_prune(messages: Sequence[AgentMessage], plan: PrunePlan) -> tuple[AgentMessage, ...]:
    """Return the messages with the placeholders of the plan. The other messages stay the same objects."""
    changed = {edit.message_index for edit in plan.edits}

    return tuple(
        _prune_message(message, [edit for edit in plan.edits if edit.message_index == index])
        if index in changed
        else message
        for index, message in enumerate(messages)
    )


def _prune_message(message: AgentMessage, edits: Sequence[PruneEdit]) -> AgentMessage:
    replaced = {edit.part_index: edit for edit in edits}
    parts = tuple(
        part.model_copy(update={'content': replaced[index].placeholder, 'metadata': replaced[index].metadata})
        if index in replaced
        else part
        for index, part in enumerate(message.parts)
    )

    return message.model_copy(update={'parts': parts})


def _find_candidates(messages: Sequence[AgentMessage], min_tokens: int, estimate: TokenEstimate) -> list[_Candidate]:
    start = next(
        (
            index
            for index in reversed(range(len(messages)))
            for part in messages[index].parts
            if part.kind == 'compaction' or (isinstance(part, OpaqueRequestPart) and part.part_kind == 'compaction')
        ),
        0,
    )
    newest = next((index for index in reversed(range(len(messages))) if messages[index].role == 'request'), 0)
    parts = (
        (index, position, part)
        for index in range(start, newest)
        for position, part in enumerate(messages[index].parts)
        if isinstance(part, ToolReturnPart)
        and part.outcome in ('success', 'failed')
        and part.content_file_digests is None
        and (part.metadata is None or (isinstance(part.metadata, dict) and 'ovid_pruned' not in part.metadata))
    )
    sized = ((*place, estimate(AgentMessage(role='request', parts=(place[2],)))) for place in parts)

    return [candidate for candidate in sized if candidate[3] >= min_tokens]


def _find_supersede(candidate: _Candidate, messages: Sequence[AgentMessage]) -> str | None:
    """Return why a later successful result supersedes a `read`: it reads the same window or all of the resource."""
    index, position, part, _ = candidate
    metadata = part.metadata
    if part.tool_name != 'read' or not isinstance(metadata, dict) or 'url' not in metadata:
        return None

    window = (metadata.get('scheme'), metadata['url'], metadata.get('offset'), metadata.get('next_offset'))
    later = [
        (later.tool_name, later.metadata)
        for later_index in range(index, len(messages))
        for later_position, later in enumerate(messages[later_index].parts)
        if (later_index, later_position) > (index, position)
        and isinstance(later, ToolReturnPart)
        and later.outcome == 'success'
        and isinstance(later.metadata, dict)
    ]
    if any(
        name == part.tool_name
        and (read.get('scheme'), read.get('url')) == window[:2]
        and (
            (read.get('offset') in (None, 1) and read.get('next_offset') is None and not read.get('truncated'))
            or (read.get('offset'), read.get('next_offset')) == window[2:]
        )
        for name, read in later
    ):
        return 'replaced by a later read of the same resource'
    return 'replaced by a later change of the same file' if _is_file_changed(metadata, later) else None


def _is_file_changed(metadata: dict[str, JsonValue], later: Sequence[tuple[str, JsonValue]]) -> bool:
    resource = metadata.get('resource')
    path = resource.get('path') if metadata.get('scheme') == 'file' and isinstance(resource, dict) else None
    return path is not None and any(
        isinstance(change, dict) and path in (change.get('path'), change.get('destination'))
        for _, result in later
        if isinstance(result, dict) and isinstance(found := result.get('changes'), list)
        for change in found
    )


def _build_edit(
    candidate: _Candidate, superseded: bool, messages: Sequence[AgentMessage], stubs: Mapping[str, PruneStub]
) -> PruneEdit:
    """Build a placeholder from the call, the result metadata and the estimate, so it has the same bytes every time."""
    index, position, part, tokens = candidate
    reason: PruneReason = 'superseded' if superseded else 'aged'
    call = next(
        (
            call
            for message in messages
            for call in message.parts
            if isinstance(call, ToolCallPart) and call.tool_call_id == part.tool_call_id
        ),
        None,
    )
    stub = stubs.get(part.tool_name)
    summary = stub(call, part) if stub is not None and call is not None else None
    if summary is None and superseded:
        url = part.metadata['url'] if isinstance(part.metadata, dict) else None
        summary = f'{part.tool_name} result for {url}, about {tokens} tokens, {_find_supersede(candidate, messages)}'
    elif summary is None:
        summary = f'{part.tool_name} result, about {tokens} tokens'

    return PruneEdit(
        message_index=index,
        part_index=position,
        reason=reason,
        tokens=tokens,
        placeholder=f'[Pruned: {summary}. Read pruned://{part.tool_call_id} to get the original output.]',
        metadata={
            **(part.metadata if isinstance(part.metadata, dict) else {}),
            'ovid_pruned': {'reason': reason, 'tokens': tokens},
        },
    )
