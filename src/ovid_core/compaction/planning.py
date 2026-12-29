import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import accumulate, groupby
from operator import attrgetter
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


@dataclass(frozen=True, slots=True)
class _Candidate:
    message_index: int
    part_index: int
    part: ToolReturnPart
    superseded: str | None
    """Why a later result replaces this `read`, or `None`."""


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
    keep_recent = int(rules.keep_recent_ratio * context_window)
    tail = next(index for index, total in enumerate(totals) if total <= keep_recent)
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

    aged_end = tail if manual or above else 0
    chosen = [
        candidate
        for candidate in _find_candidates(messages)
        if (candidate.superseded is None and candidate.message_index < aged_end)
        or (
            candidate.superseded is not None
            and (gate != 'warm_tail' or totals[candidate.message_index + 1] <= rules.warm_tail_tokens)
        )
    ]
    edits = _build_edits(chosen, messages, stubs, estimate=estimate, min_tokens=rules.min_result_tokens)
    # One message holds the results of parallel calls, so its saving counts once for all its edits.
    reclaimed = sum(
        sizes[index] - estimate(_prune_message(messages[index], tuple(group)))
        for index, group in groupby(edits, key=attrgetter('message_index'))
    )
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


def _find_candidates(messages: Sequence[AgentMessage]) -> Iterator[_Candidate]:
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
    superseded = _find_superseded(messages)
    for index in range(start, newest):
        for position, part in enumerate(messages[index].parts):
            if (
                isinstance(part, ToolReturnPart)
                and part.outcome in ('success', 'failed')
                and part.content_file_digests is None
                and (part.metadata is None or (isinstance(part.metadata, dict) and 'ovid_pruned' not in part.metadata))
            ):
                yield _Candidate(index, position, part, superseded.get((index, position)))


def _find_superseded(messages: Sequence[AgentMessage]) -> dict[tuple[int, int], str]:
    """Return why a later successful result replaces a `read`, by the message index and the part index of the read.

    One pass from the end knows all later results: a read of the same window, a read of all of the resource,
    and a change of the same file.
    """
    windows: set[str] = set()
    complete: set[str] = set()
    changed: set[str] = set()
    reasons: dict[tuple[int, int], str] = {}
    for index in reversed(range(len(messages))):
        for position, part in reversed(tuple(enumerate(messages[index].parts))):
            if not isinstance(part, ToolReturnPart) or not isinstance(metadata := part.metadata, dict):
                continue
            offset, next_offset = metadata.get('offset'), metadata.get('next_offset')
            # The values can be any JSON value, so the keys are JSON text.
            resource = json.dumps((metadata.get('scheme'), metadata.get('url')))
            window = json.dumps((resource, offset, next_offset))
            if part.tool_name == 'read' and 'url' in metadata:
                if resource in complete or window in windows:
                    reasons[index, position] = 'replaced by a later read of the same resource'
                elif _get_file_path(metadata) in changed:
                    reasons[index, position] = 'replaced by a later change of the same file'
            if part.outcome != 'success':
                continue
            changed.update(_find_changed_paths(metadata))
            if part.tool_name == 'read':
                windows.add(window)
                if offset in (None, 1) and next_offset is None and not metadata.get('truncated'):
                    complete.add(resource)

    return reasons


def _get_file_path(metadata: dict[str, JsonValue]) -> str | None:
    resource = metadata.get('resource')
    path = resource.get('path') if metadata.get('scheme') == 'file' and isinstance(resource, dict) else None

    return path if isinstance(path, str) else None


def _find_changed_paths(metadata: dict[str, JsonValue]) -> Iterator[str]:
    changes = metadata.get('changes')
    for change in changes if isinstance(changes, list) else ():
        if isinstance(change, dict):
            yield from (path for key in ('path', 'destination') if isinstance(path := change.get(key), str))


def _build_edits(
    candidates: Sequence[_Candidate],
    messages: Sequence[AgentMessage],
    stubs: Mapping[str, PruneStub],
    *,
    estimate: TokenEstimate,
    min_tokens: int,
) -> tuple[PruneEdit, ...]:
    """Build the edits of the results that have at least `min_tokens`."""
    calls: dict[str | None, ToolCallPart] = {}
    for message in messages:
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                calls.setdefault(part.tool_call_id, part)

    sized = ((candidate, estimate(AgentMessage(role='request', parts=(candidate.part,)))) for candidate in candidates)

    return tuple(
        _build_edit(candidate, tokens, calls.get(candidate.part.tool_call_id), stubs)
        for candidate, tokens in sized
        if tokens >= min_tokens
    )


def _build_edit(
    candidate: _Candidate, tokens: int, call: ToolCallPart | None, stubs: Mapping[str, PruneStub]
) -> PruneEdit:
    """Build a placeholder from the call, the result metadata and the estimate, so it has the same bytes every time."""
    part, superseded = candidate.part, candidate.superseded
    reason: PruneReason = 'aged' if superseded is None else 'superseded'
    metadata = part.metadata if isinstance(part.metadata, dict) else {}
    stub = stubs.get(part.tool_name)
    summary = stub(call, part) if stub is not None and call is not None else None
    if summary is None and superseded is not None:
        summary = f'{part.tool_name} result for {metadata["url"]}, about {tokens} tokens, {superseded}'
    elif summary is None:
        summary = f'{part.tool_name} result, about {tokens} tokens'

    return PruneEdit(
        message_index=candidate.message_index,
        part_index=candidate.part_index,
        reason=reason,
        tokens=tokens,
        placeholder=f'[Pruned: {summary}. Read pruned://{part.tool_call_id} to get the original output.]',
        metadata={**metadata, 'ovid_pruned': {'reason': reason, 'tokens': tokens}},
    )
