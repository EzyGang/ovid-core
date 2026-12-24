from enum import StrEnum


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
