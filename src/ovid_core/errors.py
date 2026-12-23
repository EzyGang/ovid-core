from enum import StrEnum
from typing import Literal

from pydantic import JsonValue

from ovid_core.policy import ProviderFailureKind


class ErrorCode(StrEnum):
    USAGE_LIMIT = 'usage_limit'
    CONTEXT_WINDOW = 'context_window'
    PROVIDER_RATE_LIMIT = 'provider_rate_limit'
    PROVIDER_UNAVAILABLE = 'provider_unavailable'
    PROVIDER_AUTH = 'provider_auth'
    PROVIDER_INVALID_REQUEST = 'provider_invalid_request'
    PROVIDER_ERROR = 'provider_error'
    TIMEOUT = 'timeout'
    CANCELLED = 'cancelled'
    INTERNAL = 'internal'
    NOTHING_TO_RESUME = 'nothing_to_resume'
    RESUME_LIMIT_EXCEEDED = 'resume_limit_exceeded'
    DUPLICATE_REQUEST = 'duplicate_request'
    EXTENSION_COLLISION = 'extension_collision'
    RUN_NOT_ACTIVE = 'run_not_active'
    STEER_QUEUE_FULL = 'steer_queue_full'
    MODEL_STOPPED = 'model_stopped'

    @property
    def retryable(self) -> bool:
        return self in {
            ErrorCode.PROVIDER_RATE_LIMIT,
            ErrorCode.PROVIDER_UNAVAILABLE,
            ErrorCode.TIMEOUT,
            ErrorCode.STEER_QUEUE_FULL,
        }


class OvidCoreError(Exception):
    code: ErrorCode = ErrorCode.INTERNAL

    def __init__(self, *args: object, details: dict[str, JsonValue] | None = None) -> None:
        super().__init__(*args)
        self.details: dict[str, JsonValue] = details or {}


class ConfigurationError(OvidCoreError):
    pass


class CredentialError(OvidCoreError):
    code = ErrorCode.PROVIDER_AUTH


class AuthenticationError(CredentialError):
    pass


class CodexAuthError(AuthenticationError):
    pass


class ClaudeAuthError(AuthenticationError):
    pass


class ClaudeLoginRejectedError(ClaudeAuthError):
    pass


class ProviderError(OvidCoreError):
    def __init__(
        self,
        message: str = 'Provider request failed',
        *,
        failure_kind: ProviderFailureKind = ProviderFailureKind.UNKNOWN,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(
            message,
            details={
                'failure_kind': failure_kind.value,
                'status_code': status_code,
                'provider_code': provider_code,
                'retry_after_seconds': retry_after_seconds,
            },
        )
        self.failure_kind = failure_kind
        self.status_code = status_code
        self.provider_code = provider_code
        self.retry_after_seconds = retry_after_seconds
        self.code = {
            ProviderFailureKind.AUTHENTICATION: ErrorCode.PROVIDER_AUTH,
            ProviderFailureKind.RATE_LIMIT: ErrorCode.PROVIDER_RATE_LIMIT,
            ProviderFailureKind.TIMEOUT: ErrorCode.TIMEOUT,
            ProviderFailureKind.UNAVAILABLE: ErrorCode.PROVIDER_UNAVAILABLE,
            ProviderFailureKind.INVALID_REQUEST: ErrorCode.PROVIDER_INVALID_REQUEST,
            ProviderFailureKind.UNKNOWN: ErrorCode.PROVIDER_ERROR,
        }[failure_kind]


class PersistenceError(OvidCoreError):
    pass


class PersistenceConflictError(PersistenceError):
    pass


class ModelResolutionError(OvidCoreError):
    pass


class AgentConstructionError(OvidCoreError):
    pass


class AgentRunError(OvidCoreError):
    pass


class AgentTimeoutError(AgentRunError, TimeoutError):
    code = ErrorCode.TIMEOUT


class ModelStopError(AgentRunError):
    code = ErrorCode.MODEL_STOPPED


class UsageLimitError(AgentRunError):
    code = ErrorCode.USAGE_LIMIT


class ContextWindowError(UsageLimitError):
    code = ErrorCode.CONTEXT_WINDOW


class AgentRunInputError(AgentRunError):
    pass


class RunNotActiveError(AgentRunError):
    """Refuse a message for a run that has ended."""

    code = ErrorCode.RUN_NOT_ACTIVE


class CompactionUnavailableError(AgentRunInputError):
    """Refuse a manual compaction for an agent without a compaction capability."""


class DeferredToolAnswerError(AgentRunInputError):
    pass


class NothingToResumeError(AgentRunInputError):
    code = ErrorCode.NOTHING_TO_RESUME


class ResumeLimitError(AgentRunInputError):
    """Refuse to resume a conversation whose runs stopped too many times in a row."""

    code = ErrorCode.RESUME_LIMIT_EXCEEDED

    def __init__(self, count: int) -> None:
        super().__init__(f'Run was interrupted {count} times. Send a new prompt.')


class ToolError(OvidCoreError):
    pass


class ToolValidationError(ToolError):
    pass


class ToolExecutionError(ToolError):
    pass


class ToolRetryError(ToolExecutionError):
    pass


class ToolTimeoutError(ToolExecutionError, TimeoutError):
    pass


class ToolApprovalRequired(OvidCoreError):
    """Ask the application to approve the current tool call before the tool runs it."""

    def __init__(self, metadata: dict[str, JsonValue] | None = None) -> None:
        super().__init__('Tool call requires approval')
        self.metadata = metadata


class ToolDeferred(OvidCoreError):
    """Give the current tool call to the application, which supplies its result in a later run."""

    def __init__(
        self,
        metadata: dict[str, JsonValue] | None = None,
        *,
        kind: Literal['external', 'question'] = 'external',
    ) -> None:
        super().__init__('Tool call is deferred')
        self.metadata = metadata
        self.kind: Literal['external', 'question'] = kind


class ExtensionCollisionError(AgentConstructionError):
    code = ErrorCode.EXTENSION_COLLISION


type PluginPhase = Literal['discover', 'load', 'config', 'register', 'startup', 'build', 'shutdown']


class PluginError(OvidCoreError):
    def __init__(
        self,
        message: str = 'Plugin operation failed',
        *,
        plugin_id: str | None = None,
        phase: PluginPhase | None = None,
    ) -> None:
        super().__init__(message)
        self.plugin_id = plugin_id
        self.phase: PluginPhase | None = phase


type SessionHookPhase = Literal['before_fork', 'before_compact']


class SessionHookError(OvidCoreError):
    def __init__(self, *, hook: str, phase: SessionHookPhase) -> None:
        super().__init__(f'Session hook {hook} failed during {phase}')
        self.hook = hook
        self.phase: SessionHookPhase = phase


class TransportError(OvidCoreError):
    pass


class ServerConstructionError(TransportError):
    pass
