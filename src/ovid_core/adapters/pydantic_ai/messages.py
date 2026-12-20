from collections.abc import Callable, Iterable, Sequence

from pydantic import ValidationError
from pydantic_ai.messages import CompactionPart as PydanticCompactionPart
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse
from pydantic_ai.usage import RequestUsage as PydanticRequestUsage

from ovid_core.adapters.pydantic_ai._request_parts import (
    build_opaque_request_part,
    convert_request_part_from_pydantic,
    convert_request_part_to_pydantic,
)
from ovid_core.adapters.pydantic_ai._response_parts import (
    build_opaque_response_part,
    convert_response_part_from_pydantic,
    convert_response_part_to_pydantic,
)
from ovid_core.adapters.pydantic_ai.usage import convert_request_usage_from_pydantic
from ovid_core.errors import ProviderError
from ovid_core.messages.models import AgentMessage, MessagePart, is_same_committed_message
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.usage.models import RequestUsage


def convert_message_from_pydantic(value: ModelMessage) -> AgentMessage:
    try:
        if isinstance(value, ModelRequest):
            return AgentMessage(
                role='request',
                parts=tuple(
                    _convert_part_from_pydantic(part, convert_request_part_from_pydantic, build_opaque_request_part)
                    for part in value.parts
                ),
                run_id=RunId(value.run_id) if value.run_id is not None else None,
                conversation_id=ConversationId(value.conversation_id) if value.conversation_id is not None else None,
                timestamp=value.timestamp,
                instructions=value.instructions,
                state=value.state,
            )

        return AgentMessage(
            role='response',
            parts=tuple(
                _convert_part_from_pydantic(part, convert_response_part_from_pydantic, build_opaque_response_part)
                for part in value.parts
            ),
            run_id=RunId(value.run_id) if value.run_id is not None else None,
            conversation_id=ConversationId(value.conversation_id) if value.conversation_id is not None else None,
            timestamp=value.timestamp,
            request_usage=convert_request_usage_from_pydantic(
                value.usage,
                provider_namespace=value.provider_name or 'pydantic_ai',
                model_name=value.model_name,
            ),
            model_name=value.model_name,
            provider_name=value.provider_name,
            provider_response_id=value.provider_response_id,
            provider_details={
                key: True if key == 'compaction' else detail
                for key, detail in (value.provider_details or {}).items()
                if key in {'compaction', 'fallback', 'input_transformations'} and detail
            }
            or None,
            finish_reason=value.finish_reason,
            state=value.state,
        )
    except (TypeError, ValidationError, ValueError) as error:
        raise ProviderError('Pydantic AI returned an unsupported or invalid message') from error


def convert_messages_to_pydantic(values: Iterable[AgentMessage]) -> tuple[ModelMessage, ...]:
    """Convert a history for the model, without the messages that hold app entries."""
    return tuple(convert_message_to_pydantic(value) for value in values if not value.holds_app_entries)


def keep_app_entries(
    history: Sequence[AgentMessage],
    sent: Sequence[ModelMessage],
    compacted: Sequence[ModelMessage],
) -> tuple[AgentMessage, ...]:
    """Return `compacted` with the messages of `history` that hold app entries.

    `sent` holds the Pydantic AI messages of `history`, and `compacted` replaces them.
    The messages at the end of `compacted` that are the same objects as in `sent`, or pruned copies of them, keep their
    app entries in place.
    The app entries of the replaced messages go directly before the first compaction part of the replacement.
    Without a compaction part, they go after the replacement.
    """
    kept = 0
    while kept < min(len(sent), len(compacted)) and (
        compacted[-1 - kept] is sent[-1 - kept]
        or is_same_committed_message(
            convert_message_from_pydantic(compacted[-1 - kept]), convert_message_from_pydantic(sent[-1 - kept])
        )
    ):
        kept += 1
    positions = [index for index, message in enumerate(history) if not message.holds_app_entries]
    replaced = len(sent) - kept
    split = positions[replaced] if replaced < len(positions) else len(history)

    replacement = compacted[: len(compacted) - kept]
    summary = next(
        (
            index
            for index, message in enumerate(replacement)
            if any(isinstance(part, PydanticCompactionPart) for part in message.parts)
        ),
        len(replacement),
    )
    converted = [convert_message_from_pydantic(message) for message in replacement]
    entries = (message for message in history[:split] if message.holds_app_entries)
    tail = iter(compacted[len(compacted) - kept :])
    retained = (
        message if message.holds_app_entries else convert_message_from_pydantic(next(tail))
        for message in history[split:]
    )

    return (*converted[:summary], *entries, *converted[summary:], *retained)


def convert_message_to_pydantic(value: AgentMessage) -> ModelMessage:
    try:
        if value.role == 'request':
            return ModelRequest(
                parts=tuple(convert_request_part_to_pydantic(part) for part in value.parts),
                timestamp=value.timestamp,
                instructions=value.instructions,
                run_id=str(value.run_id) if value.run_id is not None else None,
                conversation_id=str(value.conversation_id) if value.conversation_id is not None else None,
                state='interrupted' if value.state == 'interrupted' else 'complete',
            )
        if value.timestamp is None:
            raise ValueError('response messages require a timestamp for upstream conversion')

        assert value.request_usage is not None

        return ModelResponse(
            parts=tuple(convert_response_part_to_pydantic(part) for part in value.parts),
            usage=_convert_request_usage_to_pydantic(value.request_usage),
            model_name=value.model_name,
            timestamp=value.timestamp,
            provider_name=value.provider_name,
            provider_response_id=value.provider_response_id,
            provider_details=value.provider_details,
            finish_reason=value.finish_reason,
            run_id=str(value.run_id) if value.run_id is not None else None,
            conversation_id=str(value.conversation_id) if value.conversation_id is not None else None,
            state=value.state,
        )
    except (TypeError, ValidationError, ValueError) as error:
        raise ProviderError('Normalized message cannot be converted to Pydantic AI') from error


def _convert_part_from_pydantic[Part](
    value: Part,
    typed: Callable[[Part], MessagePart],
    opaque: Callable[[Part], MessagePart],
) -> MessagePart:
    """Convert to a typed part, or to an opaque part when the typed part cannot hold the value."""
    try:
        return typed(value)
    except ValidationError:
        return opaque(value)


def _convert_request_usage_to_pydantic(value: RequestUsage) -> PydanticRequestUsage:
    if len(value.provider_details) > 1:
        raise ValueError('request usage cannot contain details from multiple providers')

    details = next(iter(value.provider_details.values()), {})

    return PydanticRequestUsage(**value.model_dump(exclude={'provider_details', 'model_name'}), details=details)
