import json
from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol

from pydantic import Field, JsonValue, NonNegativeInt

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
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

    def get_prompt_doc(self) -> str:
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

    With `automatic=False`, only `prune_now` prunes. The planner applies fixed rules, and two of them scale with the
    context window of the request model. The adapter does not prune automatically when that window is unknown.
    The capability gives the `pruned://` scheme. The model can read it only when the agent also has `ReadCapability`.
    """

    originals: PrunedResultStore
    automatic: bool = True
    stubs: Mapping[str, PruneStub] = MappingProxyType({})
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:

        contributions = CapabilityContributions[Deps](resource_schemes=(PrunedResultSchemeHandler(self.originals),))
        object.__setattr__(self, 'contributions', contributions)
