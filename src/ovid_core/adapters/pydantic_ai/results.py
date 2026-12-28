import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from pydantic import ValidationError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.run import AgentRunResult
from pydantic_ai.tools import DeferredToolRequests as PydanticDeferredToolRequests

from ovid_core.adapters.pydantic_ai._deferred_tools import convert_deferred_requests_from_pydantic
from ovid_core.adapters.pydantic_ai.messages import convert_message_from_pydantic, keep_app_entries
from ovid_core.adapters.pydantic_ai.usage import convert_usage_from_pydantic
from ovid_core.errors import ContextWindowError, ProviderError, UsageLimitError
from ovid_core.messages.models import AgentMessage, MessagePart, ToolCallPart
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.runtime.results import (
    DeferredRunResult,
    PartialRunResult,
    ResultMetadataEntry,
    RunOutcome,
    RunResult,
    _build_boundary,
)
from ovid_core.tools.models import ToolApproval
from ovid_core.usage.models import Usage


@dataclass(frozen=True, slots=True)
class RunTranscript:
    """The history that a run continues, and the messages that start the run delta before the Pydantic AI messages.

    `upstream` holds the message objects that Pydantic AI received for `history`.
    The result history keeps the messages with app entries of `history`, also when a capability replaces the objects.
    `None` always keeps `history`, because the closing request of interrupted calls must start the delta.
    """

    history: tuple[AgentMessage, ...] = ()
    upstream: tuple[ModelMessage, ...] | None = ()
    leading: tuple[AgentMessage, ...] = ()


def convert_result_from_pydantic[Output](
    value: AgentRunResult[Output] | AgentRunResult[Output | PydanticDeferredToolRequests],
    *,
    approvals: Mapping[str, ToolApproval] = MappingProxyType({}),
    transcript: RunTranscript = RunTranscript(),
    redactor: SecretRedactor = SecretRedactor(),
) -> RunResult[Output] | DeferredRunResult:
    try:
        messages, history = _build_run_messages(value.new_messages(), value.all_messages(), transcript)
        run_id = RunId(value.run_id)
        request_usage = tuple(
            message.request_usage
            for message in messages
            if message.run_id == run_id and message.request_usage is not None
        )
        usage = convert_usage_from_pydantic(value.usage, request_usage)
        conversation_id = ConversationId(value.conversation_id)
        output = value.output
        if isinstance(output, PydanticDeferredToolRequests):
            return DeferredRunResult(
                requests=convert_deferred_requests_from_pydantic(output, approvals),
                messages=messages,
                history=history,
                usage=usage,
                run_id=run_id,
                conversation_id=conversation_id,
            )

        return RunResult[Output](
            # The messages keep the text of the model, because a later run sends them back to it.
            output=redactor.redact(output) if isinstance(output, str) else output,
            messages=messages,
            history=history,
            usage=usage,
            run_id=run_id,
            conversation_id=conversation_id,
            metadata=tuple(
                ResultMetadataEntry(key=key, value=item) for key, item in sorted((value.metadata or {}).items())
            ),
        )
    except (TypeError, ValidationError, ValueError) as error:
        raise ProviderError('Pydantic AI returned an invalid run result') from error


def convert_partial_from_pydantic(
    captured: Sequence[ModelMessage],
    *,
    error: BaseException,
    run_id: RunId,
    conversation_id: ConversationId,
    usage: Usage,
    transcript: RunTranscript,
) -> PartialRunResult | None:
    """Build the transcript of a failed run from the messages that `capture_run_messages` kept.

    Returns `None` when the run added no message. Interrupted responses lose tool calls whose arguments are not JSON.
    """
    start = next((index for index, message in enumerate(captured) if message.run_id == str(run_id)), None)
    if start is None:
        return None

    messages, history = _build_run_messages(captured[start:], captured, transcript)
    outcome, error_type, text = _classify_ending(error)
    boundary = _build_boundary(run_id, conversation_id, outcome, text)

    return PartialRunResult(
        messages=(*map(_drop_unparsable_calls, messages), boundary),
        history=(*map(_drop_unparsable_calls, history), boundary),
        usage=usage,
        run_id=run_id,
        conversation_id=conversation_id,
        outcome=outcome,
        error_type=error_type,
        message=text,
    )


def _build_run_messages(
    new_messages: Sequence[ModelMessage],
    all_messages: Sequence[ModelMessage],
    transcript: RunTranscript,
) -> tuple[tuple[AgentMessage, ...], tuple[AgentMessage, ...]]:
    """Return the run delta and the history."""
    messages = (*transcript.leading, *map(convert_message_from_pydantic, new_messages))
    earlier = all_messages[: len(all_messages) - len(new_messages)]
    upstream = transcript.upstream
    if upstream is None:
        return messages, (*transcript.history, *messages)

    return messages, (*keep_app_entries(transcript.history, upstream, earlier), *messages)


def _classify_ending(error: BaseException) -> tuple[RunOutcome, str, str]:
    """Classify a normalized run error as an outcome, an error type and a message that is safe to store."""
    if isinstance(error, asyncio.CancelledError):
        return 'cancelled', 'CancelledError', 'Run cancelled'

    outcome: RunOutcome = 'failed'
    if isinstance(error, ContextWindowError):
        outcome = 'context_overflow'
    elif isinstance(error, UsageLimitError):
        outcome = 'usage_limit'
    elif isinstance(error, TimeoutError):
        outcome = 'timeout'

    return outcome, type(error).__name__, str(error) or 'Agent run failed'


def _drop_unparsable_calls(message: AgentMessage) -> AgentMessage:
    if message.state != 'interrupted':
        return message

    return message.model_copy(
        update={'parts': tuple(part for part in message.parts if not _is_unparsable_call(part))},
    )


def _is_unparsable_call(part: MessagePart) -> bool:
    if not isinstance(part, ToolCallPart) or not isinstance(part.arguments, str) or not part.arguments:
        return False
    try:
        json.loads(part.arguments)
    except ValueError:
        return True

    return False
