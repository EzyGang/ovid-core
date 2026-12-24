import httpx2
import pytest

from ovid_core.adapters.pydantic_ai import ClaudeSubscriptionModelFactory, CodexSubscriptionModelFactory
from ovid_core.authentication import (
    ProviderRegistry,
    create_claude_subscription_provider_definition,
    create_codex_subscription_provider_definition,
)
from ovid_core.claude import ClaudeAuth, MemoryClaudeTokenStore
from ovid_core.codex import CodexAuth, MemoryCodexTokenStore
from ovid_core.errors import ProviderLoginError
from tests.support.claude_api import build_claude_error_response, build_refreshed_tokens_response
from tests.support.helpers import build_codex_token_response, create_oauth_client, make_claude_tokens, make_codex_tokens


async def test_codex_login_that_is_refused_after_a_refresh_is_rejected_until_a_new_login() -> None:
    store = MemoryCodexTokenStore()
    await store.save(make_codex_tokens())
    async with (
        create_oauth_client(lambda _: build_codex_token_response()) as client,
        CodexAuth(store=store, http_client=client) as auth,
    ):
        factory = CodexSubscriptionModelFactory(
            auth=auth, backend_transport=httpx2.MockTransport(lambda _: httpx2.Response(401))
        )
        definition = create_codex_subscription_provider_definition(
            auth=auth, store=store, http_client=client, model_factory=factory
        )
        registry = ProviderRegistry((definition,))
        with pytest.raises(ProviderLoginError, match=r'^Codex subscription rejected the saved login$'):
            await registry.get_model_options()
        rejected = await registry.get_status()
        pending = await registry.get_status({'codex-subscription': 'pending'})
        await store.save(make_codex_tokens(suffix='next'))
        replaced = await registry.get_status()

    assert (rejected.configured, rejected.providers[0].state) == (True, 'rejected')
    assert (pending.configured, pending.providers[0].state) == (False, 'pending')
    assert (replaced.configured, replaced.providers[0].state) == (True, 'connected')


@pytest.mark.parametrize(
    ('status_code', 'message'),
    [(401, 'expired'), (403, 'OAuth token has been revoked. Please obtain a new token.')],
)
async def test_claude_login_that_is_refused_after_a_refresh_is_rejected_until_a_new_login(
    status_code: int, message: str
) -> None:
    store = MemoryClaudeTokenStore()
    await store.save(make_claude_tokens())
    async with (
        create_oauth_client(build_refreshed_tokens_response) as client,
        ClaudeAuth(store=store, http_client=client) as auth,
    ):
        factory = ClaudeSubscriptionModelFactory(
            auth=auth,
            backend_transport=httpx2.MockTransport(lambda _: build_claude_error_response(status_code, message)),
        )
        definition = create_claude_subscription_provider_definition(
            auth=auth, store=store, http_client=client, model_factory=factory
        )
        registry = ProviderRegistry((definition,))
        with pytest.raises(ProviderLoginError, match=r'^Claude subscription rejected the saved login$'):
            await registry.get_model_options()
        rejected = await registry.get_status()
        await store.save(make_claude_tokens(suffix='next'))
        replaced = await registry.get_status()

    assert (rejected.providers[0].state, replaced.providers[0].state) == ('rejected', 'connected')
