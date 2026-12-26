import httpx2
import pytest

from ovid_core.adapters.pydantic_ai import CodexSubscriptionModelFactory, get_known_models
from ovid_core.codex import CodexAuth
from ovid_core.config import ModelConfig
from ovid_core.errors import ClaudeAuthError
from tests.support.claude_api import build_claude_error_response, open_claude_factory
from tests.support.helpers import make_claude_tokens


_KNOWN = sorted(model.model for model in get_known_models() if model.provider == 'anthropic')
_LISTED = {'data': [{'id': 'claude-sonnet-5', 'type': 'model'}, {'id': 'claude-haiku-5-5', 'type': 'model'}]}


async def test_provider_options_list_the_models_and_cache_them_by_credential_revision() -> None:
    requests: list[httpx2.Request] = []

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if 'anthropic-version' not in request.headers:
            return build_claude_error_response(400, 'anthropic-version: header is required')
        return httpx2.Response(200, json=_LISTED)

    async with open_claude_factory(handle_backend_request) as (factory, store):
        option = await factory.load_provider_options()
        await factory.load_provider_options()
        await store.save(make_claude_tokens(suffix='next'))
        await factory.load_provider_options()

    assert option.value == 'claude-subscription'
    assert [model.value for model in option.models] == ['claude-haiku-5-5', 'claude-sonnet-5']
    assert len(requests) == 2
    assert requests[0].url.path == '/v1/models'
    assert requests[0].headers['authorization'] == 'Bearer sk-ant-oat01-old'
    assert 'oauth-2025-04-20' in requests[0].headers['anthropic-beta']


@pytest.mark.parametrize(
    'response',
    [
        build_claude_error_response(500, 'down'),
        httpx2.Response(200, content=b'not json'),
        httpx2.Response(200, json={'data': []}),
    ],
)
async def test_provider_options_fall_back_to_the_known_anthropic_models(response: httpx2.Response) -> None:
    async with open_claude_factory(lambda _request: response) as (factory, _store):
        option = await factory.load_provider_options()

    assert [model.value for model in option.models] == _KNOWN


async def test_provider_options_raise_an_authentication_error_after_a_rejected_retry() -> None:
    requests: list[httpx2.Request] = []

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return build_claude_error_response(403, 'forbidden')

    async with open_claude_factory(handle_backend_request) as (factory, _store):
        with pytest.raises(ClaudeAuthError):
            await factory.load_provider_options()

    assert len(requests) == 1


async def test_build_sends_other_providers_to_the_fallback_factory() -> None:
    async with open_claude_factory(lambda _request: httpx2.Response(500)) as (factory, _store):
        async with CodexAuth.create_ephemeral() as auth:
            chain = CodexSubscriptionModelFactory(auth=auth, fallback=factory)
            claude = await chain.build(
                model_id='claude', config=ModelConfig(provider='claude-subscription', model='claude-sonnet-5')
            )
            test = await chain.build(model_id='test', config=ModelConfig(provider='test', model='test'))

    assert (claude.model_name, test.model_name) == ('claude-sonnet-5', 'test')
