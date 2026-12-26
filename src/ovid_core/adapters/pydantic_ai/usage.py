from pydantic import ValidationError
from pydantic_ai.usage import RequestUsage as PydanticRequestUsage
from pydantic_ai.usage import RunUsage as PydanticRunUsage

from ovid_core.errors import ProviderError
from ovid_core.usage.models import RequestUsage, Usage


_TOKEN_FIELDS = (
    'input_tokens',
    'output_tokens',
    'cache_read_tokens',
    'cache_write_tokens',
    'input_audio_tokens',
    'output_audio_tokens',
    'cache_audio_read_tokens',
)


def convert_request_usage_from_pydantic(
    value: PydanticRequestUsage,
    *,
    provider_namespace: str,
    model_name: str | None,
) -> RequestUsage:
    details = {key: item for key, item in value.details.items() if item is not None}
    payload = {field: getattr(value, field) for field in _TOKEN_FIELDS}
    payload['provider_details'] = {provider_namespace: details} if details else {}
    payload['model_name'] = model_name

    try:
        return RequestUsage.model_validate(payload)
    except ValidationError as error:
        raise ProviderError('Provider returned invalid usage data') from error


def convert_usage_from_pydantic(value: PydanticRunUsage, requests: tuple[RequestUsage, ...]) -> Usage:
    remaining = Usage.from_requests(requests)
    usage = convert_aggregate_usage_from_pydantic(value).model_copy(
        update={'provider_details': remaining.provider_details, 'models': remaining.models}
    )
    if not usage.is_total_of(requests):
        raise ProviderError('Provider aggregate usage is inconsistent with request usage')

    return usage


def convert_aggregate_usage_from_pydantic(value: PydanticRunUsage) -> Usage:
    try:
        return Usage.model_validate(
            {
                'request_count': value.requests,
                'tool_calls': value.tool_calls,
                **{field: getattr(value, field) for field in _TOKEN_FIELDS},
            }
        )
    except ValidationError as error:
        raise ProviderError('Provider returned invalid aggregate usage data') from error
