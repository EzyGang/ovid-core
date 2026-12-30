import asyncio
from typing import Any

from pydantic import JsonValue, TypeAdapter
from pydantic_core import to_jsonable_python

from ovid_core.errors import DeferredToolAnswerError
from ovid_core.messages.models import AgentMessage, find_pending_tool_calls
from ovid_core.messages.redaction import redact_message
from ovid_core.persistence import ConversationStore, DeferredToolRequestStore
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.runtime.results import DeferredRunResult, PartialRunResult, RunResult, _with_ending
from ovid_core.server.errors import _build_server_error, _DeferredToolsUnavailableError
from ovid_core.server.models import AgentRunRequest, AgentRunResponse
from ovid_core.tools.deferred import DeferredToolRequests, DeferredToolResume, InterruptedRunResume


_JSON_VALUE_ADAPTER = TypeAdapter(JsonValue)


async def _load_stored_resume(
    store: ConversationStore | None,
    conversation_id: ConversationId,
    messages: tuple[AgentMessage, ...],
    request: AgentRunRequest,
) -> DeferredToolResume | InterruptedRunResume | None:
    """Build resume input from the request and the stored pending calls.

    Client answers never supply call kinds or metadata.
    """
    if request.resume:
        return InterruptedRunResume()
    if request.answers is None:
        return None
    if not isinstance(store, DeferredToolRequestStore):
        raise _DeferredToolsUnavailableError

    record = await store.load_deferred_requests(conversation_id)
    requests = None if record is None else _select_open_requests(record, messages)
    if requests is None:
        raise DeferredToolAnswerError('The conversation has no stored pending tool calls to answer')

    return requests.resume(request.answers)


def _select_open_requests(
    record: DeferredToolRequests, messages: tuple[AgentMessage, ...]
) -> DeferredToolRequests | None:
    """Return the stored calls that have no result yet. A pending call without a record makes an answer impossible."""
    pending = {call.tool_call_id for call in find_pending_tool_calls(messages)}
    calls = tuple(call for call in record.calls if call.tool_call_id in pending)

    return DeferredToolRequests(calls=calls) if calls and len(calls) == len(pending) else None


def _build_stopped_partial(
    partial: PartialRunResult | None,
    error: BaseException,
    deadline: asyncio.Timeout,
) -> PartialRunResult | None:
    """Label the partial with the error that the server reports when its request timeout cancelled the run."""
    if partial is None or not (isinstance(error, asyncio.CancelledError) and deadline.expired()):
        return partial

    failure = _build_server_error(TimeoutError())

    return _with_ending(partial, outcome='timeout', error_type=TimeoutError.__name__, message=failure.message)


def _build_response_from_result(
    result: RunResult[Any] | DeferredRunResult, redactor: SecretRedactor
) -> AgentRunResponse:
    """Build what the client shows. The store keeps the messages of the result itself."""
    output: JsonValue = None
    requests: DeferredToolRequests | None = None
    if isinstance(result, DeferredRunResult):
        requests = result.requests
    else:
        output = redactor.redact_json(_JSON_VALUE_ADAPTER.validate_python(to_jsonable_python(result.output)))

    return AgentRunResponse(
        output=output,
        messages=tuple(redact_message(message, redactor) for message in result.messages),
        usage=result.usage,
        run_id=result.run_id,
        conversation_id=result.conversation_id,
        requests=requests,
    )
