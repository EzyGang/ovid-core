from typing import TypeGuard

from pydantic_ai.capabilities import TRANSIENT_MODEL_ERRORS
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelQuotaExceededError,
)

from ovid_core.errors import AuthenticationError, ErrorCode
from ovid_core.policy import ProviderFailureKind


# Gateways and catalog providers send these failures as plain HTTP errors, so only the status and the text show them.
_TEXT_RULES: dict[type[ModelAPIError], tuple[tuple[int, ...], tuple[str, ...]]] = {
    ModelContextWindowExceededError: (
        (400, 413),
        (
            'context_length_exceeded',
            'context_window_exceeded',
            'maximum context length',
            'prompt is too long',
            'too many tokens',
            'input token count',
        ),
    ),
    ModelQuotaExceededError: (
        (402, 429),
        (
            'insufficient_quota',
            'quota exceeded',
            'out of budget',
            'billing',
            'usage limit reached',
            'credit balance',
            'subscription_sharing_usage_limit_exceeded',
        ),
    ),
}


def find_chained_error[Error: BaseException](error: BaseException | None, error_type: type[Error]) -> Error | None:
    while error is not None:
        if isinstance(error, error_type):
            return error
        error = error.__cause__ or error.__context__

    return None


def classify_provider_failure(error: BaseException) -> ProviderFailureKind:
    if isinstance(error, TimeoutError):
        return ProviderFailureKind.TIMEOUT
    if isinstance(error, ModelHTTPError):
        if error.status_code in (401, 403):
            return ProviderFailureKind.AUTHENTICATION
        if error.status_code == 429:
            return ProviderFailureKind.RATE_LIMIT
        if error.status_code in (408, 504):
            return ProviderFailureKind.TIMEOUT
        if error.status_code >= 500:
            return ProviderFailureKind.UNAVAILABLE

        return ProviderFailureKind.INVALID_REQUEST
    if isinstance(error, ModelAPIError):
        # The provider SDK reports a failed login refresh as a connection error.
        login_error = find_chained_error(error, AuthenticationError)
        if login_error is not None and login_error.code is not ErrorCode.PROVIDER_UNAVAILABLE:
            return ProviderFailureKind.AUTHENTICATION

        return ProviderFailureKind.UNAVAILABLE

    return ProviderFailureKind.UNKNOWN


def _is_error_of(error: BaseException, category: type[ModelAPIError]) -> bool:
    if isinstance(error, category):
        return True
    status_codes, markers = _TEXT_RULES[category]
    if not isinstance(error, ModelHTTPError) or error.status_code not in status_codes:
        return False

    pending = [error.body, error.provider_error_code, error.provider_error_type]
    values: list[str] = []
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.get(key) for key in ('error', 'code', 'type', 'message') if key in value)
        elif isinstance(value, str):
            values.append(value.casefold())
    detail = ' '.join(values)

    return any(marker in detail for marker in markers)


def is_context_window_error(error: BaseException) -> bool:
    return _is_error_of(error, ModelContextWindowExceededError)


def is_quota_error(error: BaseException) -> bool:
    return _is_error_of(error, ModelQuotaExceededError)


def should_fallback(error: Exception) -> bool:
    return is_quota_error(error) or classify_provider_failure(error) in {
        ProviderFailureKind.RATE_LIMIT,
        ProviderFailureKind.TIMEOUT,
        ProviderFailureKind.UNAVAILABLE,
    }


def starts_recovery_cycle(error: Exception) -> TypeGuard[ModelAPIError]:
    if isinstance(error, ModelHTTPError) and error.provider_retry_hint is False:
        return False

    return isinstance(error, TRANSIENT_MODEL_ERRORS) and not is_quota_error(error)
