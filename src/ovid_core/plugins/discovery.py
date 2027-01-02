from importlib.metadata import Distribution, EntryPoint, entry_points, version

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import Specifier, SpecifierSet
from packaging.utils import canonicalize_name

from ovid_core.errors import PluginError
from ovid_core.plugins.models import OvidPlugin, PluginCatalog, PluginCatalogEntry


PLUGIN_ENTRY_POINT_GROUP = 'ovid_core.plugins.v1'


def discover_plugins() -> PluginCatalog:
    core_version = version('ovid-core')
    entries: dict[str, PluginCatalogEntry] = {}

    for entry_point in entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        plugin_id = entry_point.name
        distribution = entry_point.dist
        if distribution is None:
            raise PluginError(
                f'Plugin {plugin_id!r} has no distribution metadata', plugin_id=plugin_id, phase='discover'
            )
        if plugin_id in entries:
            message = (
                f'Plugin {plugin_id!r} is declared by {entries[plugin_id].distribution!r} and {distribution.name!r}'
            )
            raise PluginError(message, plugin_id=plugin_id, phase='discover')

        requires_ovid_core, reason = _check_ovid_core_compatibility(distribution, core_version=core_version)
        entries[plugin_id] = PluginCatalogEntry(
            id=plugin_id,
            distribution=distribution.name,
            version=distribution.version,
            entry_point=entry_point.value,
            requires_ovid_core=requires_ovid_core,
            compatible=reason is None,
            reason=reason,
        )

    return PluginCatalog(entries=tuple(entries.values()))


def _check_ovid_core_compatibility(distribution: Distribution, *, core_version: str) -> tuple[str | None, str | None]:
    requirements: list[Requirement] = []
    for requirement in distribution.requires or ():
        try:
            requirements.append(Requirement(requirement))
        except InvalidRequirement:
            return None, f'Distribution {distribution.name!r} has an invalid requirement: {requirement}'

    specifier = next(
        (
            requirement.specifier
            for requirement in requirements
            if canonicalize_name(requirement.name) == 'ovid-core'
            and (requirement.marker is None or requirement.marker.evaluate())
        ),
        None,
    )
    if specifier is None:
        return None, None

    # Released plugins have a maximum version, and they still work. The plugin API version tells when they do not.
    accepted = SpecifierSet(
        Specifier(f'>={item.version}') if item.operator == '~=' else item
        for item in specifier
        if item.operator not in {'<', '<='}
    )
    if accepted.contains(core_version, prereleases=True):
        return str(specifier), None
    return str(specifier), f'Plugin requires ovid-core{specifier}, but ovid-core {core_version} is installed'


def load_plugin(entry: PluginCatalogEntry) -> OvidPlugin:
    if not entry.compatible:
        raise PluginError(f'Plugin {entry.id!r} cannot load: {entry.reason}', plugin_id=entry.id, phase='load')

    try:
        plugin = EntryPoint(name=entry.id, value=entry.entry_point, group=PLUGIN_ENTRY_POINT_GROUP).load()
    except Exception as error:
        raise PluginError(f'Plugin {entry.id!r} failed to import: {error}', plugin_id=entry.id, phase='load') from error

    if not isinstance(plugin, OvidPlugin):
        raise PluginError(f'Plugin {entry.id!r} does not implement OvidPlugin', plugin_id=entry.id, phase='load')
    if plugin.id != entry.id:
        message = f'Plugin {entry.id!r} reports a different ID: {plugin.id!r}'
        raise PluginError(message, plugin_id=entry.id, phase='load')
    if plugin.api_version != 1:
        message = f'Plugin {entry.id!r} uses unsupported API version {plugin.api_version!r}'
        raise PluginError(message, plugin_id=entry.id, phase='load')

    return plugin
