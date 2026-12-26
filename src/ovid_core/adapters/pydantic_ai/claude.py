import asyncio
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, cast

import httpx2
from anthropic import AsyncAnthropic
from pydantic import ConfigDict, ValidationError
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import ModelRequestParameters, StreamedResponse
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.settings import ModelSettings

from ovid_core.adapters.pydantic_ai._anthropic_fallback import FallbackBoundaryAnthropicModel
from ovid_core.adapters.pydantic_ai._claude_http import (
    SESSION_HEADER,
    _ClaudeHttpxAuth,
    _ClaudeTransport,
    get_error_code,
)
from ovid_core.adapters.pydantic_ai._subscription import ClientClosingModel, build_subscription_provider_option
from ovid_core.adapters.pydantic_ai.models import (
    DefaultModelFactory,
    _find_context_window,
    _get_capabilities,
    get_known_models,
)
from ovid_core.claude.auth import ClaudeAuth
from ovid_core.claude.identity import ClaudeCodeIdentity
from ovid_core.config.models import ModelConfig
from ovid_core.errors import ClaudeAuthError
from ovid_core.models import BaseModel
from ovid_core.routing.factory import ModelFactory
from ovid_core.routing.models import ModelHandle
from ovid_core.routing.options import ModelProviderOption


_PROVIDER = 'claude-subscription'


class _ClaudeModelInfo(BaseModel):
    model_config = ConfigDict(extra='ignore', frozen=True)

    id: str


class _ClaudeModelList(BaseModel):
    model_config = ConfigDict(extra='ignore', frozen=True)

    data: tuple[_ClaudeModelInfo, ...]


class ClaudeSubscriptionModelFactory:
    def __init__(
        self,
        *,
        auth: ClaudeAuth,
        fallback: ModelFactory | None = None,
        backend_transport: httpx2.AsyncBaseTransport | None = None,
        identity: ClaudeCodeIdentity | None = None,
    ) -> None:
        self._auth = auth
        self._config = auth.config
        self._fallback: ModelFactory = fallback or DefaultModelFactory()
        self._backend_transport = backend_transport
        self._identity = identity or ClaudeCodeIdentity()
        self._model_names: tuple[str, ...] = ()
        self._model_revision: int | None = None
        self._model_lock = asyncio.Lock()

    async def load_provider_options(self) -> ModelProviderOption:
        model_names = await self._list_model_names() or tuple(
            sorted(model.model for model in get_known_models() if model.provider == 'anthropic')
        )

        return build_subscription_provider_option(_PROVIDER, model_names)

    async def build(self, *, model_id: str, config: ModelConfig) -> ModelHandle:
        if config.provider != _PROVIDER:
            return await self._fallback.build(model_id=model_id, config=config)

        client = AsyncAnthropic(
            auth_token='claude-oauth',
            base_url=self._config.api_base_url,
            http_client=self._create_http_client(),
            max_retries=0,
        )
        runtime = _ClaudeModel(
            config.model,
            provider=AnthropicProvider(anthropic_client=client),
            settings=cast(ModelSettings, config.settings) or None,
        )

        return ModelHandle(
            model_id=model_id,
            model_name=runtime.model_name,
            capabilities=_get_capabilities(runtime, image_input=config.image_input),
            runtime=runtime,
            context_window=await _find_context_window(runtime),
        )

    def _create_http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            auth=_ClaudeHttpxAuth(self._auth, self._identity),
            transport=_ClaudeTransport(self._backend_transport or httpx2.AsyncHTTPTransport()),
        )

    async def _list_model_names(self) -> tuple[str, ...]:
        async with self._model_lock:
            revision = await self._auth._get_credential_revision()
            if not self._model_names or revision != self._model_revision:
                self._model_names = await self._fetch_model_names()
                self._model_revision = revision
            return self._model_names

    async def _fetch_model_names(self) -> tuple[str, ...]:
        try:
            async with self._create_http_client() as http_client:
                # The Models API rejects a request without a version, and only the SDK client adds one by itself.
                response = await http_client.get(
                    f'{self._config.api_base_url}/v1/models',
                    params={'limit': 1000},
                    headers={'anthropic-version': '2023-06-01'},
                )
            if response.status_code in {401, 403}:
                raise ClaudeAuthError('The Claude subscription rejected the model list request')
            response.raise_for_status()
            listed = _ClaudeModelList.model_validate_json(response.content)
        except httpx2.HTTPError, ValidationError:
            return ()

        return tuple(sorted(model.id for model in listed.data))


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
