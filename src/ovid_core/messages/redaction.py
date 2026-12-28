from collections.abc import Sequence
from typing import Any

from ovid_core.messages.content import TextContent, UserContent
from ovid_core.messages.models import AgentMessage, MessagePart, UserPromptPart
from ovid_core.redaction import SecretRedactor


def redact_user_content(
    content: str | Sequence[UserContent], redactor: SecretRedactor
) -> str | tuple[UserContent, ...]:
    if isinstance(content, str):
        return redactor.redact(content)

    return tuple(
        item.model_copy(update={'content': redactor.redact(item.content)}) if isinstance(item, TextContent) else item
        for item in content
    )


def redact_message(message: AgentMessage, redactor: SecretRedactor) -> AgentMessage:
    """Return a copy of a stored message for display. A run must continue from the original message."""
    instructions = message.instructions
    return message.model_copy(
        update={
            'parts': tuple(_redact_part(part, redactor) for part in message.parts),
            'instructions': None if instructions is None else redactor.redact(instructions),
        }
    )


def _redact_part(part: MessagePart, redactor: SecretRedactor) -> MessagePart:
    if isinstance(part, UserPromptPart):
        return part.model_copy(update={'content': redact_user_content(part.content, redactor)})

    texts = ('content', 'arguments', 'metadata', 'message', 'instructions', 'payload', 'data')
    update: dict[str, Any] = {name: redactor.redact_json(getattr(part, name)) for name in texts if hasattr(part, name)}

    return part.model_copy(update=update)
