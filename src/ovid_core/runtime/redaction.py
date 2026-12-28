from ovid_core.redaction import SecretRedactor
from ovid_core.runtime.events import (
    AgentEvent,
    CapabilityEvent,
    RunFailedEvent,
    ToolCallEvent,
    ToolProgressEvent,
    ToolResultEvent,
)


def redact_event(event: AgentEvent, redactor: SecretRedactor) -> AgentEvent:
    """Redact the texts of an event that is complete in itself. `StreamRedactor` redacts the text deltas.

    A `ToolDeferredEvent` stays unchanged, because the user approves the exact arguments, and an application runs an
    external tool with them.
    """
    match event:
        case ToolCallEvent():
            names = ('arguments',)
        case ToolResultEvent():
            names = ('content', 'metadata')
        case ToolProgressEvent():
            names = ('message', 'data')
        case CapabilityEvent():
            names = ('payload',)
        case RunFailedEvent():
            names = ('message', 'details')
        case _:
            return event

    return event.model_copy(update={name: redactor.redact_json(getattr(event, name)) for name in names})
