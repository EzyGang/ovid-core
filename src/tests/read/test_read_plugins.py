import pytest
from pytest_mock import MockerFixture

from ovid_core.config import OvidConfig, PluginConfig
from ovid_core.errors import PluginError
from ovid_core.plugins import PluginHost, ScopedPluginRegistrar
from ovid_core.read import ReadArguments, Resource, ResourceSpec
from tests.support.plugin_consumer import build_plugin_catalog
from tests.support.resource_consumer import FakePages, FakeScheme, read_context, read_factory, read_tool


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


async def test_the_handlers_of_an_active_plugin_serve_read(mocker: MockerFixture) -> None:
    config = OvidConfig(plugins={'acme': PluginConfig()})

    async with PluginHost.activate(config, build_plugin_catalog(mocker, ResourcePlugin())) as host:
        tool = await read_tool(factory=read_factory(schemes=host.resource_schemes, formats=host.content_formats))
    result = await tool.execute(read_context(), ReadArguments(path='pr://123'))

    assert [handler.id for handler in host.resource_schemes] == ['acme.pr']
    assert [handler.id for handler in host.content_formats] == ['acme.pages']
    assert str(result.content).endswith('one\ntwo')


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
