import asyncio

from ovid_core.errors import (
    AgentRunError,
    AuthenticationError,
    ContextWindowError,
    CredentialError,
    DeferredToolAnswerError,
    ErrorCode,
    ExtensionCollisionError,
    NothingToResumeError,
    OvidCoreError,
    ProviderError,
    ProviderLoginError,
    ResumeLimitError,
    RunNotActiveError,
    TransportError,
)
from ovid_core.runs.errors import _DuplicateRequestError
from ovid_core.runtime.events import AgentEvent, RunFailedEvent
from ovid_core.runtime.identifiers import RunId
from ovid_core.server.models import ProviderErrorDetails, ServerErrorResponse


class _UnknownAgentError(TransportError):
    pass


class _AuthorizationDeniedError(TransportError):
    pass


class _UnknownCommandError(TransportError):
    pass


class _CommandExecutionError(TransportError):
    def __init__(self, cause: Exception) -> None:
        # An agent run error has a text for the user. The text of another error can hold private data.
        super().__init__(str(cause) if isinstance(cause, AgentRunError) else 'Command execution failed')


class _ConversationBusyError(TransportError):
    def __init__(self, run_id: RunId | None) -> None:
        super().__init__('Conversation already has an active run' if run_id else 'Conversation has an active operation')
        self.run_id = run_id


class _EntryNotFoundError(TransportError):
    pass


class _ForkCancelledError(TransportError):
    def __init__(self, reason: str | None) -> None:
        super().__init__(reason or 'A session hook cancelled the operation')


class _ConversationTreeUnsupportedError(TransportError):
    pass


class _InvalidCommandArgumentsError(TransportError):
    pass


class _DeferredToolsUnavailableError(TransportError):
    pass


class _SteerQueueFullError(TransportError):
    code = ErrorCode.STEER_QUEUE_FULL


class _NothingPendingError(TransportError):
    pass


def _build_server_error(error: BaseException) -> ServerErrorResponse:
    if isinstance(error, asyncio.CancelledError):
        return ServerErrorResponse(code='run_cancelled', message='Run cancelled')

    if isinstance(error, AuthenticationError):
        message = 'Provider authentication failed'
        if isinstance(error, ProviderLoginError):
            message = str(error)
        elif error.code is ErrorCode.PROVIDER_UNAVAILABLE:
            message = 'The provider cannot be reached. Check the network connection and try again.'
        return ServerErrorResponse(code='authentication_error', message=message)

    if isinstance(error, CredentialError):
        return ServerErrorResponse(code='credential_error', message='Provider credentials are unavailable')

    if isinstance(error, TimeoutError):
        return ServerErrorResponse(code='timeout', message='Request timed out')

    if isinstance(error, OvidCoreError):
        return _build_ovid_error_response(error)

    return ServerErrorResponse(code='internal_error', message='Internal server error')


def _build_ovid_error_response(error: OvidCoreError) -> ServerErrorResponse:
    if isinstance(error, _UnknownAgentError):
        return ServerErrorResponse(code='agent_not_found', message='Agent was not found')

    if isinstance(error, _UnknownCommandError):
        return ServerErrorResponse(code='command_not_found', message='Command was not found')

    if isinstance(error, _AuthorizationDeniedError):
        return ServerErrorResponse(code='forbidden', message='Request is not authorized')

    if isinstance(error, _ConversationBusyError):
        return ServerErrorResponse(code='conversation_busy', message=str(error), run_id=error.run_id)

    if isinstance(error, _ForkCancelledError):
        return ServerErrorResponse(code='fork_cancelled', message=str(error))

    if isinstance(error, _EntryNotFoundError):
        return ServerErrorResponse(code='entry_not_found', message='Conversation entry was not found')

    if isinstance(error, _ConversationTreeUnsupportedError):
        return ServerErrorResponse(
            code='conversation_tree_unsupported', message='Conversation store does not support trees'
        )

    if isinstance(error, _InvalidCommandArgumentsError):
        return ServerErrorResponse(code='invalid_request', message='Command arguments are invalid')

    if isinstance(error, _DuplicateRequestError):
        return ServerErrorResponse(code=error.code, message=str(error), run_id=error.run_id)

    if isinstance(error, _DeferredToolsUnavailableError):
        return ServerErrorResponse(
            code='deferred_tools_unavailable', message='Server cannot resume deferred tool calls'
        )

    if isinstance(error, RunNotActiveError):
        return ServerErrorResponse(code=error.code, message='Run is not active')

    if isinstance(error, _SteerQueueFullError):
        return ServerErrorResponse(code=error.code, message='Conversation has too many pending messages')

    if isinstance(error, _NothingPendingError):
        return ServerErrorResponse(code='nothing_pending', message='Conversation has no pending reports')

    if isinstance(error, _CommandExecutionError):
        return ServerErrorResponse(code='command_failed', message=str(error))

    if isinstance(error, ContextWindowError):
        return ServerErrorResponse(code='context_window_exceeded', message=str(error))

    if isinstance(error, DeferredToolAnswerError):
        return ServerErrorResponse(code='invalid_tool_answers', message=str(error))

    if isinstance(error, NothingToResumeError | ResumeLimitError | ExtensionCollisionError):
        return ServerErrorResponse(code=error.code, message=str(error))

    if isinstance(error, ProviderError):
        return ServerErrorResponse(
            code='provider_error',
            message=str(error),
            provider=ProviderErrorDetails.model_validate(error.details),
        )

    if isinstance(error, AgentRunError):
        return ServerErrorResponse(code='agent_run_failed', message=str(error))

    return ServerErrorResponse(code='server_failure', message='Server operation failed')


def _run_failed_event(
    error: BaseException,
    failure: ServerErrorResponse,
    *,
    after: AgentEvent,
    persisted: bool,
) -> RunFailedEvent:
    match error:
        case OvidCoreError():
            code, details = error.code, error.details
        case asyncio.CancelledError():
            code, details = ErrorCode.CANCELLED, {}
        case TimeoutError():
            code, details = ErrorCode.TIMEOUT, {}
        case _:
            code, details = ErrorCode.INTERNAL, {}

    return RunFailedEvent(
        run_id=after.run_id,
        conversation_id=after.conversation_id,
        sequence=after.sequence + 1,
        error_type=type(error).__name__,
        message=failure.message,
        code=code,
        retryable=code.retryable,
        details=details,
        persisted=persisted,
    )
