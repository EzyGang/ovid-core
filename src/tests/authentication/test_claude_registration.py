from typing import cast

import httpx2
import pytest
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import ClaudeSubscriptionModelFactory, CodexSubscriptionModelFactory
from ovid_core.authentication import (
    AuthenticationFlowDescriptor,
    ClaudeProviderParts,
    ProviderRegistry,
    create_default_provider_registry,
)
from ovid_core.claude import ClaudeAuth, MemoryClaudeTokenStore
from ovid_core.codex import CodexAuth, MemoryCodexTokenStore
from ovid_core.errors import ClaudeAuthError
from ovid_core.routing import KnownModel, ModelProviderOption, SelectionOption, build_model_selection_options
from tests.support.claude_oauth import FakeClaudeServer, build_claude_config
from tests.support.helpers import make_claude_tokens


def _build_registry(mocker: MockerFixture, claude: ClaudeProviderParts | None, *excluded: str) -> ProviderRegistry:
    mocker.patch(
        'ovid_core.authentication.providers.get_available_api_key_model_options',
        return_value=build_model_selection_options(models=(KnownModel(provider='openai', model='gpt'),)),
    )
    return create_default_provider_registry(
        api_key_store=lambda _provider: mocker.AsyncMock(),
        codex_auth=cast(CodexAuth, mocker.Mock()),
        codex_store=MemoryCodexTokenStore(),
        http_client=mocker.Mock(),
        model_factory=cast(CodexSubscriptionModelFactory, mocker.Mock()),
        excluded_provider_ids=excluded,
        claude=claude,
    )


def _build_parts(mocker: MockerFixture, auth: ClaudeAuth, store: MemoryClaudeTokenStore) -> ClaudeProviderParts:
    option = ModelProviderOption(
        value='claude-subscription',
        label='Claude subscription',
        models=(SelectionOption(value='claude-sonnet-5', label='claude-sonnet-5'),),
    )
    factory = cast(ClaudeSubscriptionModelFactory, mocker.Mock())
    factory.load_provider_options = mocker.AsyncMock(return_value=option)
    return ClaudeProviderParts(auth=auth, store=store, model_factory=factory)


async def test_claude_provider_registers_after_codex_only_with_its_parts(mocker: MockerFixture) -> None:
    store = MemoryClaudeTokenStore()
    await store.save(make_claude_tokens())
    auth = mocker.Mock(is_login_rejected=mocker.AsyncMock(return_value=False))
    parts = _build_parts(mocker, cast(ClaudeAuth, auth), store)

    without_parts = _build_registry(mocker, None)
    registry = _build_registry(mocker, parts)
    excluded = _build_registry(mocker, parts, 'claude-subscription')
    status = await registry.get_status()
    models = await registry.get_provider('claude-subscription').fetch_models()

    assert [definition.id for definition in without_parts.definitions] == ['codex-subscription', 'openai']
    assert [definition.id for definition in registry.definitions] == [
        'codex-subscription',
        'claude-subscription',
        'openai',
    ]
    assert [definition.id for definition in excluded.definitions] == ['codex-subscription', 'openai']
    claude = status.providers[1]
    assert (claude.label, claude.state) == ('Claude subscription', 'connected')
    assert claude.flows == (
        AuthenticationFlowDescriptor(id='browser', label='Browser login'),
        AuthenticationFlowDescriptor(id='code', label='Paste code'),
    )
    assert models.models[0].value == 'claude-sonnet-5'


async def test_ended_login_makes_the_provider_disconnected(mocker: MockerFixture) -> None:
    server = FakeClaudeServer(refresh=lambda _: httpx2.Response(400, json={'error': 'invalid_grant'}))
    store = MemoryClaudeTokenStore()
    await store.save(make_claude_tokens(expired=True))
    async with (
        server.create_client() as client,
        ClaudeAuth(store=store, http_client=client, config=build_claude_config()) as auth,
    ):
        registry = _build_registry(mocker, _build_parts(mocker, auth, store))
        assert (await registry.get_status()).providers[1].state == 'connected'
        with pytest.raises(ClaudeAuthError, match='Log in again'):
            await auth._request_tokens()
        status = await registry.get_status()
        await registry.get_provider('claude-subscription').disconnect()

    assert status.providers[1].state == 'disconnected'
