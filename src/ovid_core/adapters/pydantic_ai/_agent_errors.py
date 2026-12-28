import re

from pydantic import JsonValue, ValidationError
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAPIError,
    ModelHTTPError,
    OutputTokenLimitExceeded,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ModelResponse

from ovid_core.adapters.pydantic_ai._provider_errors import classify_provider_failure, is_context_window_error
from ovid_core.errors import (
    AgentRunError,
    AgentTimeoutError,
    AuthenticationError,
    ContextWindowError,
    CredentialError,
    ErrorCode,
    ModelStopError,
    OvidCoreError,
    ProviderError,
    UsageLimitError,
)
from ovid_core.policy import ProviderFailureKind


# Provider values can hold free text from the model or the prompt. Only short tokens are safe to report.
_STOP_TOKEN = re.compile(r'[a-z0-9_]{1,40}')


def normalize_run_error(error: Exception) -> OvidCoreError:
    # Parallel work of one step fails as a group, and the first member started the failure.
    while isinstance(error, ExceptionGroup):
        error = error.exceptions[0]
    input_limit_exceeded = isinstance(error, UsageLimitExceeded) and 'per_request_input_tokens_limit' in str(error)
    if input_limit_exceeded or is_context_window_error(error):
        return ContextWindowError('Model context window is full. Compact the conversation or start a new one')
    if isinstance(error, AuthenticationError):
        if error.code is ErrorCode.PROVIDER_UNAVAILABLE:
            kind = ProviderFailureKind.UNAVAILABLE
            return ProviderError(f'Provider request failed ({kind})', failure_kind=kind)
        return AuthenticationError('Provider authentication failed')
    if isinstance(error, CredentialError):
        return CredentialError('Provider credentials are unavailable')
    if isinstance(error, OvidCoreError):
        return error
    if classify_provider_failure(error) is ProviderFailureKind.AUTHENTICATION:
        return AuthenticationError('Provider authentication failed')
    if isinstance(error, TimeoutError):
        return AgentTimeoutError('Agent run timed out')
    if isinstance(error, UsageLimitExceeded):
        return UsageLimitError('Agent usage limit exceeded')
    if isinstance(error, ValidationError):
        return AgentRunError('Pydantic AI returned invalid agent data')
    if isinstance(error, OutputTokenLimitExceeded | ContentFilterError):
        return _build_model_stop_error(error)
    if not isinstance(error, ModelAPIError):
        return AgentRunError('Agent run failed', details={'cause': type(error).__name__})

    kind = classify_provider_failure(error)
    status_code = error.status_code if isinstance(error, ModelHTTPError) else None
    message = f'Provider request failed ({kind})'
    if status_code is not None:
        message = f'Provider request failed ({kind}, status {status_code})'
    if status_code == 404:
        message = f'{message}. Check that the provider offers the model {error.model_name!r} to this account'
    if error.retry_after is not None:
        message = f'{message}. The provider asked for a wait of {error.retry_after:g} seconds before a retry'

    return ProviderError(
        message,
        failure_kind=kind,
        status_code=status_code,
        provider_code=error.provider_error_code,
        retry_after_seconds=error.retry_after,
    )


def _build_model_stop_error(error: OutputTokenLimitExceeded | ContentFilterError) -> ModelStopError:
    finish_reason = 'content_filter' if isinstance(error, ContentFilterError) else 'length'
    messages = error.conversation.messages if error.conversation is not None else []
    response = next((message for message in reversed(messages) if isinstance(message, ModelResponse)), None)
    provider = (response.provider_details if response is not None else None) or {}
    output_tokens = response.usage.output_tokens if response is not None else 0
    values = {
        'finish_reason': finish_reason,
        'stop_reason': provider.get('finish_reason'),
        'category': provider.get('refusal_category'),
    }
    details: dict[str, JsonValue] = {
        key: value for key, value in values.items() if isinstance(value, str) and _STOP_TOKEN.fullmatch(value)
    }
    if output_tokens > 0:
        details['output_tokens'] = output_tokens
    stop_reason = details.get('stop_reason', finish_reason)

    return ModelStopError(f'The model ended the response early (stop reason: {stop_reason})', details=details)
