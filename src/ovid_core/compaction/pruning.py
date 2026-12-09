import json
from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol

from pydantic import Field, JsonValue, NonNegativeInt

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.compaction.capability import check_trigger
from ovid_core.messages.models import AgentMessage, ToolCallPart, ToolReturnPart
from ovid_core.models import BaseModel
from ovid_core.read.errors import ResourceReadError
from ovid_core.read.models import Resource, ResourceLimits, ResourceRequest, ResourceSpec
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.base import ToolExecutionContext


type PruneStub = Callable[[ToolCallPart, ToolReturnPart], str | None]
type PruneGate = Literal['manual', 'cold_cache', 'pressure', 'warm_tail']


class PrunedResult(BaseModel):
    tool_call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    content: JsonValue
    metadata: JsonValue = None


class PrunedResultStore(Protocol):
    """Keep the original of each pruned tool result, keyed by the conversation ID and the tool call ID.

    `put` keeps the first value for a key and ignores a later value, so a repeated prune never changes an original.
    """

    @abstractmethod
    async def put(self, conversation_id: ConversationId, result: PrunedResult) -> None: ...

    @abstractmethod
    async def get(self, conversation_id: ConversationId, tool_call_id: str) -> PrunedResult | None: ...


class InMemoryPrunedResultStore:
    def __init__(self) -> None:
        self._results: dict[tuple[ConversationId, str], PrunedResult] = {}

    async def put(self, conversation_id: ConversationId, result: PrunedResult) -> None:
        self._results.setdefault((conversation_id, result.tool_call_id), result)

    async def get(self, conversation_id: ConversationId, tool_call_id: str) -> PrunedResult | None:
        return self._results.get((conversation_id, tool_call_id))


@dataclass(frozen=True, slots=True)
class PrunedResultSchemeHandler:
    """Read `pruned://<tool_call_id>` as the original output of a pruned tool result of the current conversation."""

    store: PrunedResultStore
    id: str = 'pruned'
    scheme: str = 'pruned'
    spec: ResourceSpec = ResourceSpec(backing='virtual', selectors='lines', immutable=True)

    def prompt_doc(self) -> str:
        return 'reads the original output of a tool result that Ovid pruned from the context.'

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        del request, limits
        tool_call_id = url.split('://', 1)[1]
        result = await self.store.get(context.run.conversation_id, tool_call_id)
        if result is None:
            raise ResourceReadError('not_found', f'No pruned tool result {tool_call_id} in this conversation.')
        if isinstance(result.content, str):
            return Resource(text=result.content)

        return Resource(text=json.dumps(result.content, indent=2, ensure_ascii=False), content_type='application/json')


class PruneOutcome(BaseModel):
    """The history after a prune, with the values of the `context_pruning.applied` event."""

    messages: tuple[AgentMessage, ...]
    gate: PruneGate | None
    superseded: NonNegativeInt
    aged: NonNegativeInt
    tokens_before: NonNegativeInt
    tokens_after: NonNegativeInt
    rewritten_tokens: NonNegativeInt
    first_changed_index: NonNegativeInt | None


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextPruningCapability[Deps](BaseCapability[Deps]):
    """Replace old and superseded tool results with short placeholders, and keep the provider prompt cache prefix.

    With `automatic=False`, only `prune_now` prunes. Set exactly one of `trigger_ratio` and `trigger_tokens`.
    Without `context_window`, the adapter uses the context window of the request model for `trigger_ratio`.
    The capability gives the `pruned://` scheme. The model can read it only when the agent also has `ReadCapability`.
    """

    originals: PrunedResultStore
    automatic: bool = True
    trigger_ratio: float | None = 0.5
    trigger_tokens: int | None = None
    context_window: int | None = None
    keep_recent_tokens: int = 40_000
    warm_tail_tokens: int = 8_000
    min_reclaim_tokens: int = 16_000
    min_result_tokens: int = 500
    cold_after_seconds: float = 5_400
    supersede_tools: frozenset[str] = frozenset({'read'})
    exclude_tools: frozenset[str] = frozenset()
    stubs: Mapping[str, PruneStub] = MappingProxyType({})
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        check_trigger('context pruning', self.trigger_ratio, self.trigger_tokens, self.context_window)
        sizes = (
            self.keep_recent_tokens,
            self.warm_tail_tokens,
            self.min_reclaim_tokens,
            self.min_result_tokens,
            self.cold_after_seconds,
        )
        if any(value <= 0 for value in sizes):
            raise ValueError('context pruning token and time values must be positive')

        contributions = CapabilityContributions[Deps](resource_schemes=(PrunedResultSchemeHandler(self.originals),))
        object.__setattr__(self, 'contributions', contributions)
