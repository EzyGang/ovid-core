import pytest
from pytest_mock import MockerFixture

from ovid_core.config import OvidConfig, PluginConfig
from ovid_core.errors import AgentConstructionError, PluginError
from ovid_core.plugins import PluginHost, PluginRegistrar, ScopedPluginRegistrar
from ovid_core.read import ReadArguments, Resource, ResourceSpec
from tests.support.plugin_consumer import build_plugin_catalog
from tests.support.resource_consumer import FakeFiles, FakePages, FakeScheme, read_context, read_factory, read_tool


PDF = b'%PDF-one\ftwo'


class ResourcePlugin:
    id = 'acme'
    version = '1.0.0'
    api_version = 1
    config_model = None

    def register(self, registrar: ScopedPluginRegistrar) -> None:
        registrar.register_resource_scheme(
            FakeScheme('acme.pr', 'pr', resource=Resource(data=PDF, content_type='application/pdf'))
        )
        registrar.register_content_format(FakePages(id='acme.pages'))


async def test_plugin_handlers_serve_read_after_commit() -> None:
    scope = ScopedPluginRegistrar(plugin_id='acme')
    ResourcePlugin().register(scope)

    activation = scope.commit(PluginRegistrar())
    tool = await read_tool(
        factory=read_factory(schemes=activation.resource_schemes, formats=activation.content_formats)
    )
    result = await tool.execute(read_context(), ReadArguments(path='pr://123'))

    assert [handler.id for handler in activation.resource_schemes] == ['acme.pr']
    assert [handler.id for handler in activation.content_formats] == ['acme.pages']
    assert str(result.content).endswith('one\ntwo')


async def test_plugin_host_exposes_the_committed_handlers(mocker: MockerFixture) -> None:
    config = OvidConfig(plugins={'acme': PluginConfig()})

    async with PluginHost.activate(config, build_plugin_catalog(mocker, ResourcePlugin())) as host:
        schemes, formats = host.resource_schemes, host.content_formats

    assert [handler.id for handler in schemes] == ['acme.pr']
    assert [handler.id for handler in formats] == ['acme.pages']


@pytest.mark.parametrize(
    ('handler', 'message'),
    [
        (FakeScheme('pr', 'pr'), "resource scheme ID 'pr' must start with 'acme.'"),
        (FakeScheme('acme.files', 'file', spec=ResourceSpec(backing='virtual')), "reserved scheme 'file'"),
        (FakeScheme('acme.skill', 'skill'), "reserved scheme 'skill'"),
        (FakeScheme('acme.http', 'http'), "reserved scheme 'http'"),
        (FakeScheme('acme.https', 'https'), "reserved scheme 'https'"),
    ],
)
def test_plugin_scheme_needs_a_namespaced_id_and_an_unreserved_scheme(handler: FakeScheme, message: str) -> None:
    with pytest.raises(PluginError, match=message):
        ScopedPluginRegistrar(plugin_id='acme').register_resource_scheme(handler)


def test_plugin_format_needs_a_namespaced_id() -> None:
    with pytest.raises(PluginError, match="content format ID 'pages' must start with 'acme.'"):
        ScopedPluginRegistrar(plugin_id='acme').register_content_format(FakePages())


async def test_two_plugins_that_claim_one_scheme_need_resource_prefer() -> None:
    first = FakeScheme('acme.pr', 'pr', resource=Resource(text='acme'))
    second = FakeScheme('other.pr', 'pr', resource=Resource(text='other'))
    factory = read_factory(schemes=(first, second))

    with pytest.raises(AgentConstructionError, match='Name one handler ID in resource_prefer'):
        await read_tool(factory=factory)
    tool = await read_tool(factory=factory, resource_prefer={'pr': 'acme.pr'})
    result = await tool.execute(read_context(), ReadArguments(path='pr://1'))

    assert str(result.content).endswith('acme')


async def test_app_file_handler_serves_local_reads() -> None:
    files = FakeFiles({'notes.txt': b'one\ntwo\n'})
    tool = await read_tool(resource_schemes=(files,))

    result = await tool.execute(read_context(), ReadArguments(path='notes.txt:2'))

    assert result.content == 'URL: notes.txt\nContent type: text/plain\nWindow: from 2 of 2\n\ntwo\n'
