import asyncio

import httpx2
from pydantic import ConfigDict, ValidationError

from ovid_core.adapters.pydantic_ai._claude_http import _ClaudeHttpxAuth, _ClaudeTransport
from ovid_core.adapters.pydantic_ai._model_capabilities import get_model_capabilities
from ovid_core.adapters.pydantic_ai._subscription import build_subscription_provider_option
from ovid_core.adapters.pydantic_ai.models import DefaultModelFactory, _find_context_window, get_known_models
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

        # The Anthropic SDK is about one fifth of the import time, so only a Claude model loads it.
        from ovid_core.adapters.pydantic_ai._claude_model import build_claude_model

        runtime = build_claude_model(config, base_url=self._config.api_base_url, http_client=self._create_http_client())

        return ModelHandle(
            model_id=model_id,
            model_name=runtime.model_name,
            capabilities=get_model_capabilities(runtime, image_input=config.image_input),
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
