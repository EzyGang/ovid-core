from dataclasses import dataclass

from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.usage.models import Usage


@dataclass(frozen=True, slots=True)
class RunContext[Deps]:
    deps: Deps
    run_id: RunId
    conversation_id: ConversationId
    usage: Usage = Usage()
    run_step: int = 0
    inactive_capabilities: frozenset[str] = frozenset()
    """IDs of the run capabilities whose contributions are not live in this step, such as a deferred capability that
    the model has not loaded."""
