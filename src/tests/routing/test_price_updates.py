import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import nullcontext
from dataclasses import replace
from typing import cast

import httpx2
import pytest
from genai_prices import UpdatePrices, wait_prices_updated_async
from genai_prices.data_snapshot import DataSnapshot, get_snapshot, set_custom_snapshot
from genai_prices.types import ClauseEquals
from pydantic_ai.models import Model
from pydantic_ai_harness.compaction import resolve_context_window
from pytest_mock import MockerFixture

from ovid_core.adapters.pydantic_ai import ClaudeSubscriptionModelFactory
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.routing import ModelRouter, ModelRouteRef
from tests.support.claude_api import open_claude_factory


class _UpdatePrices(UpdatePrices):
    """Add the model `new-model` with a window of 123,456 tokens to each provider, after a build waits for it."""

    def __init__(self, waiting: threading.Event) -> None:
        super().__init__()
        self._waiting = waiting

    def fetch(self) -> DataSnapshot:
        self._waiting.wait(timeout=5)
        providers = [
            replace(
                provider,
                models=[
                    replace(
                        provider.models[0],
                        id='new-model',
                        match=ClauseEquals(equals='new-model'),
                        context_window=123_456,
                    ),
                    *provider.models,
                ],
            )
            for provider in get_snapshot().providers
        ]
        return DataSnapshot(providers=providers, from_auto_update=True)


class _FailedUpdatePrices(UpdatePrices):
    def fetch(self) -> DataSnapshot:
        raise httpx2.ConnectError('offline')


@pytest.fixture(autouse=True)
def restore_snapshot() -> Iterator[None]:
    yield
    # A stopped updater thread keeps its outcome until it ends, and the next updater would report it.
    for thread in threading.enumerate():
        if thread.name == 'genai_prices:update':
            thread.join()
    set_custom_snapshot(None)


@pytest.fixture
async def factory(mocker: MockerFixture) -> AsyncIterator[ClaudeSubscriptionModelFactory]:
    mocker.patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test-key', 'OPENAI_API_KEY': 'test-key'})
    async with open_claude_factory(lambda _request: httpx2.Response(500)) as (factory, _store):
        yield factory


# The constructor of an `openai-chat` model reads the profile, so the model keeps the state from before the update.
@pytest.mark.parametrize('provider', ['anthropic', 'claude-subscription', 'openai-chat'])
async def test_a_price_update_gives_the_window_of_a_new_model_to_the_handle_and_the_runtime(
    factory: ClaudeSubscriptionModelFactory, provider: str, mocker: MockerFixture
) -> None:
    waiting = threading.Event()

    async def wait(timeout: float) -> bool:
        waiting.set()
        return await wait_prices_updated_async(timeout)

    mocker.patch('ovid_core.adapters.pydantic_ai.models.wait_prices_updated_async', new=wait)
    config = OvidConfig.model_validate(
        {
            'models': {
                'new': {'provider': provider, 'model': 'new-model', 'concurrency_limit': 2},
                'known': {'provider': 'anthropic', 'model': 'claude-sonnet-4-5'},
            },
            'routes': {'main': {'models': ['new', 'known']}},
        }
    )

    with _UpdatePrices(waiting):
        single = await factory.build(model_id='new', config=config.models['new'])
        route = (await ModelRouter(config=config, factory=factory).resolve(ModelRouteRef(name='main'))).handle

    for handle in (single, route):
        runtime = cast(Model, handle.runtime)
        assert [handle.context_window, runtime.context_window, resolve_context_window(runtime)] == [123_456] * 3


@pytest.mark.parametrize('updater', [nullcontext(), _FailedUpdatePrices()])
async def test_an_unknown_model_without_a_price_update_has_no_window(
    factory: ClaudeSubscriptionModelFactory, updater: nullcontext[None] | UpdatePrices
) -> None:
    with updater:
        handle = await factory.build(model_id='new', config=ModelConfig(provider='anthropic', model='new-model'))

    assert (handle.context_window, resolve_context_window(handle.runtime)) == (None, None)
