from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, cast

import httpx2
from anthropic import AsyncAnthropic
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import ModelSettings

from ovid_core.adapters.pydantic_ai._anthropic_fallback import FallbackBoundaryAnthropicModel
from ovid_core.adapters.pydantic_ai._claude_http import SESSION_HEADER, get_error_code
from ovid_core.adapters.pydantic_ai._subscription import ClientClosingModel
from ovid_core.config.models import ModelConfig


def build_claude_model(config: ModelConfig, *, base_url: str, http_client: httpx2.AsyncClient) -> Model:
    client = AsyncAnthropic(auth_token='claude-oauth', base_url=base_url, http_client=http_client, max_retries=0)

    return _ClaudeModel(
        config.model,
        provider=AnthropicProvider(anthropic_client=client),
        settings=cast(ModelSettings, config.settings) or None,
    )


class _ClaudeModel(ClientClosingModel, FallbackBoundaryAnthropicModel):
    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        with _copy_provider_error_codes():
            return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        settings = model_settings
        if run_context is not None and run_context.conversation_id is not None:
            headers = {**(model_settings or {}).get('extra_headers', {}), SESSION_HEADER: run_context.conversation_id}
            settings = cast(ModelSettings, {**(model_settings or {}), 'extra_headers': headers})
        with _copy_provider_error_codes():
            async with super().request_stream(messages, settings, model_request_parameters, run_context) as stream:
                yield stream


@contextmanager
def _copy_provider_error_codes() -> Generator[None]:
    """Copy the error code of the Claude error body, because Pydantic AI reads none for Anthropic."""
    try:
        yield
    except ModelHTTPError as error:
        error.provider_error_code = get_error_code(error.body)
        raise
