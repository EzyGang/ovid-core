from collections.abc import Awaitable
from dataclasses import dataclass, field

import pytest
from pytest_mock import MockerFixture

from ovid_core.config import OvidConfig, PluginConfig
from ovid_core.errors import PluginError
from ovid_core.plugins import PluginHost, ScopedPluginRegistrar
from ovid_core.sessions import BaseSessionHook
from tests.support.plugin_consumer import RecordingPlugin, plugin_catalog


@dataclass(slots=True)
class SessionHookPlugin(RecordingPlugin):
    hooks: tuple[BaseSessionHook, ...] = field(default=())

    def register(self, registrar: ScopedPluginRegistrar) -> None | Awaitable[None]:
        registrar.session_hooks(*self.hooks)
        return RecordingPlugin.register(self, registrar)


def _config(*plugin_ids: str) -> OvidConfig:
    return OvidConfig(plugins=dict.fromkeys(plugin_ids, PluginConfig()))


async def test_host_exposes_session_hooks_in_plugin_and_registration_order(mocker: MockerFixture) -> None:
    first, second, third = BaseSessionHook(), BaseSessionHook(), BaseSessionHook()
    alpha = SessionHookPlugin(id='alpha', events=[], hooks=(first, second))
    beta = SessionHookPlugin(id='beta', events=[], hooks=(third,))

    async with PluginHost.activate(_config('alpha', 'beta'), plugin_catalog(mocker, alpha, beta)) as plugins:
        assert plugins.session_hooks == (first, second, third)


async def test_failed_registration_commits_no_session_hooks(mocker: MockerFixture) -> None:
    events: list[str] = []
    plugin = SessionHookPlugin(id='alpha', events=events, failure='register', hooks=(BaseSessionHook(),))

    with pytest.raises(PluginError) as error:
        async with PluginHost.activate(_config('alpha'), plugin_catalog(mocker, plugin)):
            pass

    assert (error.value.plugin_id, error.value.phase) == ('alpha', 'register')
    assert events == []
