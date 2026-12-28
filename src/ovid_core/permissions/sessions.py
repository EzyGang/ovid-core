from collections.abc import Iterator, Mapping
from contextvars import ContextVar

from pydantic import JsonValue

from ovid_core.identifiers import ConversationId
from ovid_core.tools.deferred import DeferredToolRequest


# The user answers a foreground child agent in the conversation of its parent, so its calls follow those answers.
answering_conversation: ContextVar[ConversationId | None] = ContextVar('answering_conversation', default=None)


class SessionAnswers:
    """The "always in this session" answers of the user. They live as long as this object.

    An answer covers one tool in one conversation. For a resource it covers only the scheme of the URL, so one remote
    scheme does not approve another. For an MCP tool it covers only its server. An answer for a call that waits for the
    calls of a child agent covers the tools of these calls.
    """

    def __init__(self) -> None:
        self._answers: set[tuple[ConversationId, str, str | None]] = set()

    def remember(self, conversation_id: ConversationId, request: DeferredToolRequest) -> None:
        for tool_name, metadata in _list_waiting_calls(request):
            self._answers.add((conversation_id, tool_name, _get_scope(metadata)))

    def covers(self, conversation_id: ConversationId, tool_name: str, metadata: Mapping[str, JsonValue]) -> bool:
        # The agent of the child already compared its calls with these answers, and it still asks.
        return 'child_run' not in metadata and (conversation_id, tool_name, _get_scope(metadata)) in self._answers


def _list_waiting_calls(request: DeferredToolRequest) -> Iterator[tuple[str, Mapping[str, JsonValue]]]:
    match request.metadata:
        case {'child_run': {'calls': list() as calls}}:
            for call in calls:
                match call:
                    case {'tool_name': str() as tool_name, 'metadata': dict() | None as metadata}:
                        yield tool_name, metadata or {}
        case metadata:
            yield request.tool_name, metadata or {}


def _get_scope(metadata: Mapping[str, JsonValue]) -> str | None:
    match metadata:
        case {'mcp_server': server}:
            return f'mcp:{server}'
        case {'scheme': str() as scheme}:
            return scheme
        case _:
            return None
