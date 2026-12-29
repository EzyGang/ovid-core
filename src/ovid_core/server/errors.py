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


class _ServerError(TransportError):
    """A request that the server refuses. The client gets `response_code` and the text of the error."""

    response_code: str
    text: str

    def __init__(self, text: str | None = None, *, run_id: RunId | None = None) -> None:
        super().__init__(text or self.text)
        self.run_id = run_id


class _UnknownAgentError(_ServerError):
    response_code = 'agent_not_found'
    text = 'Agent was not found'


class _AuthorizationDeniedError(_ServerError):
    response_code = 'forbidden'
    text = 'Request is not authorized'


class _UnknownCommandError(_ServerError):
    response_code = 'command_not_found'
    text = 'Command was not found'


class _CommandExecutionError(_ServerError):
    response_code = 'command_failed'
    text = 'Command execution failed'

    def __init__(self, cause: Exception) -> None:
        # An agent run error has a text for the user. The text of another error can hold private data.
        super().__init__(str(cause) if isinstance(cause, AgentRunError) else None)


class _ConversationBusyError(_ServerError):
    response_code = 'conversation_busy'
    text = 'Conversation has an active operation'

    def __init__(self, run_id: RunId | None) -> None:
        super().__init__('Conversation already has an active run' if run_id else None, run_id=run_id)


class _EntryNotFoundError(_ServerError):
    response_code = 'entry_not_found'
    text = 'Conversation entry was not found'


class _ForkCancelledError(_ServerError):
    response_code = 'fork_cancelled'
    text = 'A session hook cancelled the operation'


class _ConversationTreeUnsupportedError(_ServerError):
    response_code = 'conversation_tree_unsupported'
    text = 'Conversation store does not support trees'


class _InvalidCommandArgumentsError(_ServerError):
    response_code = 'invalid_request'
    text = 'Command arguments are invalid'


class _DeferredToolsUnavailableError(_ServerError):
    response_code = 'deferred_tools_unavailable'
    text = 'Server cannot resume deferred tool calls'


class _SteerQueueFullError(_ServerError):
    code = ErrorCode.STEER_QUEUE_FULL
    response_code = 'steer_queue_full'
    text = 'Conversation has too many pending messages'


class _NothingPendingError(_ServerError):
    response_code = 'nothing_pending'
    text = 'Conversation has no pending reports'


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
    if isinstance(error, _ServerError):
        return ServerErrorResponse(code=error.response_code, message=str(error), run_id=error.run_id)

    if isinstance(error, _DuplicateRequestError):
        return ServerErrorResponse(code=error.code, message=str(error), run_id=error.run_id)

    if isinstance(error, RunNotActiveError):
        return ServerErrorResponse(code=error.code, message='Run is not active')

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
