import sys
from importlib.metadata import EntryPoint, EntryPoints, version
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from ovid_core.errors import PluginError
from ovid_core.plugins import (
    PLUGIN_ENTRY_POINT_GROUP,
    PluginRegistrar,
    ScopedPluginRegistrar,
    discover_plugins,
    load_plugin,
)


PLUGIN_SOURCE = """
from ovid_core.capabilities import BaseCapability


class Plugin:
    id = 'acme.demo'
    version = '1.2.0'
    api_version = 1
    config_model = None

    def register(self, registrar):
        registrar.register_capability(BaseCapability(id='acme.demo.capability'))


plugin = Plugin()
"""


@pytest.fixture
def site(tmp_path: Path, mocker: MockerFixture) -> Path:
    mocker.patch.object(sys, 'path', [str(tmp_path), *sys.path])
    mocker.patch.dict(sys.modules)
    return tmp_path


def install_plugin(
    site: Path,
    *,
    distribution: str,
    module: str,
    source: str = PLUGIN_SOURCE,
    plugin_id: str = 'acme.demo',
    requires: tuple[str, ...] = (),
) -> None:
    dist_info = site / f'{distribution.replace("-", "_")}-1.2.0.dist-info'
    dist_info.mkdir()
    requirement_lines = ''.join(f'Requires-Dist: {requirement}\n' for requirement in requires)
    (dist_info / 'METADATA').write_text(
        f'Metadata-Version: 2.1\nName: {distribution}\nVersion: 1.2.0\n{requirement_lines}'
    )
    (dist_info / 'entry_points.txt').write_text(f'[{PLUGIN_ENTRY_POINT_GROUP}]\n{plugin_id} = {module}:plugin\n')
    (site / f'{module}.py').write_text(source)


def test_discovery_lists_plugin_without_import_and_loads_it(site: Path) -> None:
    install_plugin(
        site,
        distribution='acme-demo',
        module='acme_demo',
        requires=('ovid-core>=9; python_version < "3"', 'ovid-core[server]>=0.1', 'httpx'),
    )

    entry = discover_plugins().get('acme.demo')

    assert entry is not None
    assert entry.model_dump() == {
        'id': 'acme.demo',
        'distribution': 'acme-demo',
        'version': '1.2.0',
        'entry_point': 'acme_demo:plugin',
        'requires_ovid_core': '>=0.1',
        'compatible': True,
        'reason': None,
    }
    assert 'acme_demo' not in sys.modules

    registrar = ScopedPluginRegistrar(plugin_id='acme.demo')
    load_plugin(entry).register(registrar)

    assert registrar.commit(PluginRegistrar()).capability_ids == ('acme.demo.capability',)


@pytest.mark.parametrize('limit', ['>=0.1,<0.2', '<=0.2', '~=0.1.0'])
def test_a_maximum_version_does_not_stop_a_plugin(site: Path, limit: str) -> None:
    install_plugin(site, distribution='acme-demo', module='acme_demo', requires=(f'ovid-core{limit}',))

    entry = discover_plugins().get('acme.demo')

    assert entry is not None
    assert (entry.compatible, entry.reason) == (True, None)


@pytest.mark.parametrize('minimum', ['>=9', '>=9,<10', '~=9.0'])
def test_incompatible_plugin_is_listed_with_reason_and_never_imported(site: Path, minimum: str) -> None:
    install_plugin(site, distribution='acme-future', module='acme_future', requires=(f'ovid-core{minimum}',))

    entry = discover_plugins().get('acme.demo')

    assert entry is not None
    assert not entry.compatible
    assert entry.reason == (
        f'Plugin requires ovid-core{entry.requires_ovid_core}, but ovid-core {version("ovid-core")} is installed'
    )
    with pytest.raises(PluginError, match='cannot load') as error:
        load_plugin(entry)
    assert (error.value.plugin_id, error.value.phase) == ('acme.demo', 'load')
    assert 'acme_future' not in sys.modules


@pytest.mark.parametrize(
    ('source', 'message'),
    [
        (PLUGIN_SOURCE.replace("id = 'acme.demo'", "id = 'acme.other'"), "reports a different ID: 'acme.other'"),
        (PLUGIN_SOURCE.replace('api_version = 1', 'api_version = 2'), 'unsupported API version 2'),
        ('plugin = object()', 'does not implement OvidPlugin'),
        ("raise ImportError('broken dependency')", 'failed to import: broken dependency'),
    ],
)
def test_invalid_plugin_fails_to_load_with_plugin_id(site: Path, source: str, message: str) -> None:
    install_plugin(site, distribution='acme-demo', module='acme_invalid', source=source)
    entry = discover_plugins().get('acme.demo')
    assert entry is not None
    assert entry.requires_ovid_core is None

    with pytest.raises(PluginError, match=message) as error:
        load_plugin(entry)

    assert (error.value.plugin_id, error.value.phase) == ('acme.demo', 'load')


def test_duplicate_plugin_id_names_both_distributions(site: Path) -> None:
    install_plugin(site, distribution='acme-one', module='acme_one')
    install_plugin(site, distribution='acme-two', module='acme_two')

    with pytest.raises(PluginError, match="'acme-one' and 'acme-two'|'acme-two' and 'acme-one'") as error:
        discover_plugins()

    assert (error.value.plugin_id, error.value.phase) == ('acme.demo', 'discover')


def test_invalid_requirement_marks_only_its_plugin_incompatible(site: Path) -> None:
    install_plugin(
        site, distribution='acme-broken', module='acme_broken', plugin_id='acme.broken', requires=('ovid-core >=>= 1',)
    )
    install_plugin(site, distribution='acme-demo', module='acme_demo')

    catalog = discover_plugins()
    broken = catalog.get('acme.broken')
    healthy = catalog.get('acme.demo')

    assert broken is not None
    assert healthy is not None
    assert healthy.compatible
    assert (broken.compatible, broken.requires_ovid_core, broken.reason) == (
        False,
        None,
        "Distribution 'acme-broken' has an invalid requirement: ovid-core >=>= 1",
    )
    with pytest.raises(PluginError, match='invalid requirement') as error:
        load_plugin(broken)
    assert (error.value.plugin_id, error.value.phase) == ('acme.broken', 'load')
    assert 'acme_broken' not in sys.modules


def test_entry_point_without_distribution_fails_discovery(mocker: MockerFixture) -> None:
    orphan = EntryPoint(name='acme.orphan', value='acme_orphan:plugin', group=PLUGIN_ENTRY_POINT_GROUP)
    mocker.patch('ovid_core.plugins.discovery.entry_points', return_value=EntryPoints((orphan,)))

    with pytest.raises(PluginError, match="'acme.orphan' has no distribution metadata") as error:
        discover_plugins()

    assert (error.value.plugin_id, error.value.phase) == ('acme.orphan', 'discover')
