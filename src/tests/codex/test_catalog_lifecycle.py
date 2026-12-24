import asyncio
from collections.abc import Callable

import httpx2
import pytest

from ovid_core.adapters.pydantic_ai import CodexSubscriptionModelFactory
from ovid_core.codex import CodexAuth, MemoryCodexTokenStore
from ovid_core.config import ModelConfig
from ovid_core.errors import CodexAuthError, ErrorCode, ModelResolutionError
from tests.support.helpers import fail_to_connect, make_codex_tokens


@pytest.mark.asyncio
async def test_provider_catalog_observes_replacement_and_disconnect() -> None:
    store = MemoryCodexTokenStore()
    first = make_codex_tokens()
    second = make_codex_tokens(suffix='replacement')
    await store.save(first)

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        model = (
            'first' if request.headers['authorization'].endswith(first.access_token.get_secret_value()) else 'second'
        )
        return httpx2.Response(200, json={'models': [{'slug': model, 'base_instructions': model}]})

    async with CodexAuth(store=store) as auth:
        factory = CodexSubscriptionModelFactory(
            auth=auth, backend_transport=httpx2.MockTransport(handle_backend_request)
        )
        assert tuple(model.value for model in (await factory.load_provider_options()).models) == ('first',)
        await store.save(second)
        assert tuple(model.value for model in (await factory.load_provider_options()).models) == ('second',)
        await store.delete()
        with pytest.raises(CodexAuthError):
            await factory.load_provider_options()


async def test_model_activation_auth_failure_recovers_after_credential_replacement() -> None:
    store = MemoryCodexTokenStore()
    await store.save(make_codex_tokens())
    rejected = True

    def handle_backend_request(_request: httpx2.Request) -> httpx2.Response:
        if rejected:
            return httpx2.Response(403, json={'error': 'provider-secret'})
        return httpx2.Response(200, json={'models': [{'slug': 'gpt-5', 'base_instructions': 'Instructions'}]})

    async with CodexAuth(store=store) as auth:
        factory = CodexSubscriptionModelFactory(
            auth=auth, backend_transport=httpx2.MockTransport(handle_backend_request)
        )
        with pytest.raises(CodexAuthError) as failure:
            await factory.build(model_id='primary', config=ModelConfig(provider='codex-subscription', model='gpt-5'))
        assert 'provider-secret' not in repr(failure.value)
        rejected = False
        await store.save(make_codex_tokens(suffix='replacement'))
        assert tuple(model.value for model in (await factory.load_provider_options()).models) == ('gpt-5',)


@pytest.mark.parametrize(
    ('handle_backend_request', 'code'),
    [
        (fail_to_connect, ErrorCode.PROVIDER_UNAVAILABLE),
        (lambda _: httpx2.Response(503), ErrorCode.PROVIDER_UNAVAILABLE),
        (lambda _: httpx2.Response(404), ErrorCode.INTERNAL),
        (lambda _: httpx2.Response(200, text='invalid'), ErrorCode.INTERNAL),
    ],
)
async def test_catalog_failure_tells_an_outage_from_an_invalid_answer(
    handle_backend_request: Callable[[httpx2.Request], httpx2.Response], code: ErrorCode
) -> None:
    store = MemoryCodexTokenStore()
    await store.save(make_codex_tokens())
    async with CodexAuth(store=store) as auth:
        factory = CodexSubscriptionModelFactory(
            auth=auth, backend_transport=httpx2.MockTransport(handle_backend_request)
        )
        with pytest.raises(ModelResolutionError, match='catalog request failed') as failure:
            await factory.load_provider_options()
        assert not await auth.is_login_rejected()

    assert failure.value.code is code


async def test_cancelled_activation_can_be_retried_without_a_cached_failure() -> None:
    store = MemoryCodexTokenStore()
    await store.save(make_codex_tokens())
    started = asyncio.Event()
    release = asyncio.Event()

    async def handle_backend_request(_request: httpx2.Request) -> httpx2.Response:
        started.set()
        await release.wait()
        return httpx2.Response(200, json={'models': [{'slug': 'gpt-5', 'base_instructions': 'Instructions'}]})

    async with CodexAuth(store=store) as auth:
        factory = CodexSubscriptionModelFactory(
            auth=auth, backend_transport=httpx2.MockTransport(handle_backend_request)
        )
        activation = asyncio.create_task(
            factory.build(model_id='primary', config=ModelConfig(provider='codex-subscription', model='gpt-5'))
        )
        await asyncio.wait_for(started.wait(), 2)
        activation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await activation
        release.set()
        assert tuple(model.value for model in (await factory.load_provider_options()).models) == ('gpt-5',)
