from collections.abc import Callable

import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.usage import RunUsage as PydanticRunUsage

from ovid_core import AgentUsageLimits, ProviderError, ProviderFailureKind, UsageLimitError
from ovid_core.adapters.pydantic_ai import convert_aggregate_usage_from_pydantic
from ovid_core.adapters.pydantic_ai._provider_errors import (
    classify_provider_failure,
    is_context_window_error,
    should_fallback,
)
from ovid_core.errors import CodexAuthError
from ovid_core.usage import Usage, UsageTracker


@pytest.mark.parametrize(
    ('status', 'kind', 'fallback'),
    (
        (401, ProviderFailureKind.AUTHENTICATION, False),
        (429, ProviderFailureKind.RATE_LIMIT, True),
        (408, ProviderFailureKind.TIMEOUT, True),
        (500, ProviderFailureKind.UNAVAILABLE, True),
        (400, ProviderFailureKind.INVALID_REQUEST, False),
    ),
)
def test_provider_http_failures_have_stable_fallback_classification(
    status: int,
    kind: ProviderFailureKind,
    fallback: bool,
) -> None:
    error = ModelHTTPError(status, 'model', 'provider-secret')

    assert classify_provider_failure(error) is kind
    assert should_fallback(error) is fallback


@pytest.mark.parametrize(
    ('error', 'expected'),
    (
        (
            ModelHTTPError(
                400,
                'model',
                {'error': {'code': 'context_length_exceeded', 'message': 'private prompt detail'}},
            ),
            True,
        ),
        (ModelHTTPError(413, 'model', {'message': 'Prompt is too long'}), True),
        (ModelHTTPError(400, 'model', {'error': {'message': 'invalid input'}}), False),
        (ModelHTTPError(400, 'model'), False),
        (ModelHTTPError(500, 'model', {'message': 'maximum context length'}), False),
        (RuntimeError('context_length_exceeded'), False),
    ),
)
def test_context_window_failures_use_bounded_structured_detection(error: Exception, expected: bool) -> None:
    assert is_context_window_error(error) is expected


def test_non_http_provider_failure_classification_is_stable() -> None:
    assert classify_provider_failure(TimeoutError()) is ProviderFailureKind.TIMEOUT
    assert classify_provider_failure(ModelAPIError('model', 'secret')) is ProviderFailureKind.UNAVAILABLE
    assert classify_provider_failure(RuntimeError('secret')) is ProviderFailureKind.UNKNOWN


def test_refused_login_inside_a_connection_error_does_not_select_a_fallback() -> None:
    error = ModelAPIError('model', 'Connection error.')
    error.__cause__ = CodexAuthError('Codex token refresh failed with status 401')

    assert classify_provider_failure(error) is ProviderFailureKind.AUTHENTICATION
    assert not should_fallback(error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('limits', 'usage'),
    (
        (AgentUsageLimits(requests=1), Usage(request_count=2)),
        (AgentUsageLimits(tool_calls=1), Usage(tool_calls=2)),
        (AgentUsageLimits(input_tokens=1), Usage(input_tokens=2)),
        (AgentUsageLimits(output_tokens=1), Usage(output_tokens=2)),
        (AgentUsageLimits(total_tokens=1), Usage(input_tokens=2)),
    ),
)
async def test_tracker_rejects_each_aggregate_limit(
    limits: AgentUsageLimits,
    usage: Usage,
) -> None:
    tracker = UsageTracker(limits=limits)

    with pytest.raises(UsageLimitError, match='Aggregate usage limit exceeded'):
        await tracker.add(usage)

    assert tracker.usage == usage


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('limits', 'usage', 'check', 'message'),
    (
        (
            AgentUsageLimits(input_tokens=1),
            Usage(input_tokens=1),
            UsageTracker.check_before_request,
            'input token',
        ),
        (
            AgentUsageLimits(output_tokens=1),
            Usage(output_tokens=1),
            UsageTracker.check_before_request,
            'output token',
        ),
        (
            AgentUsageLimits(total_tokens=1),
            Usage(input_tokens=1),
            UsageTracker.check_before_request,
            'total token',
        ),
        (
            AgentUsageLimits(tool_calls=1),
            Usage(tool_calls=1),
            UsageTracker.check_before_tool_call,
            'tool-call',
        ),
    ),
)
async def test_tracker_checks_boundaries_before_work(
    limits: AgentUsageLimits,
    usage: Usage,
    check: Callable[[UsageTracker], None],
    message: str,
) -> None:
    tracker = UsageTracker(limits=limits)
    await tracker.add(usage)

    with pytest.raises(UsageLimitError, match=message):
        check(tracker)


@pytest.mark.asyncio
async def test_tracker_allows_work_below_optional_limits() -> None:
    tracker = UsageTracker(limits=AgentUsageLimits(tool_calls=2))
    await tracker.add(Usage(tool_calls=1))

    tracker.check_before_request()
    tracker.check_before_tool_call()


def test_live_usage_adapter_rejects_negative_aggregates() -> None:
    with pytest.raises(ProviderError, match='invalid aggregate usage'):
        convert_aggregate_usage_from_pydantic(PydanticRunUsage(input_tokens=-1))
