from collections.abc import Sequence

from ovid_core.conversation_tree import ContextEntry, ConversationTree, MessageEntry, get_prompt_draft
from ovid_core.identifiers import EntryId, RunId
from ovid_core.messages.models import AgentMessage, RetryPromptPart, ToolReturnPart, UserPromptPart
from ovid_core.models import BaseModel
from ovid_core.runtime.results import is_boundary


class ConversationTurn(BaseModel):
    """The entries from one prompt to the next. `parent_id` is the leaf before the turn."""

    parent_id: EntryId | None
    run_ids: tuple[RunId, ...] = ()
    prompt: str | None = None


def get_turns(tree: ConversationTree) -> tuple[ConversationTurn, ...]:
    """Return the turns of the active path, the oldest first.

    A turn starts with a run whose first request has a prompt and does not answer a tool call. Each other run
    continues the turn, because it answers calls that waited, or resumes a stopped run. A run for a background report
    has the report as its prompt, so it is a turn. Content that a user sends into a run stays in the turn of that run.
    """
    turns: list[ConversationTurn] = []
    known: set[RunId] = set()
    lead: MessageEntry | None = None
    unanswered: list[UserPromptPart] = []
    for entry in tree.get_path(tree.leaf_id):
        if isinstance(entry, ContextEntry):
            continue
        message = entry.message
        if message.holds_app_entries or _is_closing(message):
            lead = lead or entry
            continue

        if not turns or (message.run_id not in known and _is_new_prompt(message, unanswered)):
            parent_id = (lead or entry).parent_id
            turns.append(ConversationTurn(parent_id=parent_id, prompt=get_prompt_draft(message)))
            unanswered.clear()
        if message.run_id is not None and message.run_id not in known:
            known.add(message.run_id)
            turns[-1] = turns[-1].model_copy(update={'run_ids': (*turns[-1].run_ids, message.run_id)})
        lead = None
        if message.role == 'response' and not is_boundary(message):
            unanswered.clear()
        unanswered.extend(part for part in message.parts if isinstance(part, UserPromptPart))

    return tuple(turns)


def _is_closing(message: AgentMessage) -> bool:
    """Identify the request that closes waiting calls before a new prompt. It belongs to the run of that prompt."""
    return (
        message.run_id is None
        and bool(message.parts)
        and all(isinstance(part, ToolReturnPart) and part.outcome == 'interrupted' for part in message.parts)
    )


def _is_new_prompt(message: AgentMessage, unanswered: Sequence[UserPromptPart]) -> bool:
    """Tell whether the first request of a run has a prompt of its own.

    Queued content can be in the request with the answers of waiting calls. An `interrupted` result is not an answer.
    A resumed run can send the prompts again that got no response.
    """
    answers = any(
        isinstance(part, RetryPromptPart) or (isinstance(part, ToolReturnPart) and part.outcome != 'interrupted')
        for part in message.parts
    )
    repeats = bool(unanswered) and all(part in message.parts for part in unanswered)

    return not answers and not repeats and any(isinstance(part, UserPromptPart) for part in message.parts)
