# Plugins

An Ovid plugin is a Python distribution that declares an entry point in the `ovid_core.plugins.v1` group.
Import the plugin contracts from `ovid_core.plugins`.

Plugin code is trusted executable code.
Discovery reads only distribution metadata.
Loading imports the plugin module.
Ovid Core does not enable or activate plugins.

## Declare a plugin

Add one entry point to the `pyproject.toml` file of the plugin distribution.
The entry-point name is the plugin ID.
The entry-point value names a module attribute that holds the plugin object.

```toml
[project]
name = "acme-ovid-tools"
version = "1.2.0"
dependencies = ["ovid-core>=0.1,<0.2"]

[project.entry-points."ovid_core.plugins.v1"]
"acme.tools" = "acme_ovid_tools.plugin:plugin"
```

Use a namespaced plugin ID.
Entry-point names share one global namespace across all installed distributions.

## Plugin object

The plugin object satisfies the `OvidPlugin` protocol:

| Member | Type | Meaning |
| --- | --- | --- |
| `id` | `str` | The plugin ID. It must equal the entry-point name. |
| `version` | `str` | The plugin version. |
| `api_version` | `Literal[1]` | The plugin API version. Ovid Core supports version `1`. |
| `config_model` | `type[BaseModel] \| None` | The model of the plugin configuration, or `None`. |
| `register(registrar)` | `None \| Awaitable[None]` | Registers factories in a `PluginRegistrar`. |

```python
from typing import Literal

from ovid_core.plugins import PluginRegistrar


class AcmeToolsPlugin:
    id = 'acme.tools'
    version = '1.2.0'
    api_version: Literal[1] = 1
    config_model = None

    def register(self, registrar: PluginRegistrar) -> None:
        registrar.register_capability_factory(
            id='acme.tools.search',
            requirements=(),
            factory=create_search_capability,
        )


plugin = AcmeToolsPlugin()
```

The factory signatures are in [Explicit plugin factories](extensions.md#explicit-plugin-factories).

## Discover plugins

`discover_plugins()` returns a `PluginCatalog`.
It reads the entry points of the `ovid_core.plugins.v1` group and the metadata of each distribution.
It does not import a plugin module.
`PluginCatalog.entries` keeps the entry-point order.
`PluginCatalog.get(plugin_id)` returns one entry or `None`.

Each `PluginCatalogEntry` contains these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | `str` | The entry-point name. |
| `distribution` | `str` | The name of the distribution that declares the entry point. |
| `version` | `str` | The version of that distribution. |
| `entry_point` | `str` | The entry-point value, for example `acme_ovid_tools.plugin:plugin`. |
| `requires_ovid_core` | `str \| None` | The version specifier of the `ovid-core` requirement. It is `None` without a requirement or with a requirement that is not valid. |
| `compatible` | `bool` | `True` when the installed `ovid-core` version satisfies the requirement. |
| `reason` | `str \| None` | A readable explanation when the entry is incompatible. |

## Version gate

Discovery checks the `Requires-Dist: ovid-core` metadata of the distribution before any import.
It compares the specifier with the installed `ovid-core` version.
The check uses these rules:

- A requirement with an environment marker that does not apply is ignored.
- Extras on the `ovid-core` requirement do not change the check.
- A distribution without an `ovid-core` requirement is compatible.
- A distribution with a requirement that is not valid is incompatible. Discovery continues with the other plugins.

Discovery raises `PluginError` with `phase='discover'` in these conditions:

- Two distributions declare the same plugin ID. The message names both distributions.
- An entry point has no distribution metadata.

Entry-point metadata of an editable install can be stale.
Reinstall the plugin after you change its entry points.

## Load a plugin

`load_plugin(entry)` imports the entry point and returns the `OvidPlugin` object.
It does not call `register`.
It raises `PluginError` with `plugin_id` and `phase='load'` in these conditions:

- The entry is incompatible. Ovid Core does not import the module.
- The import fails. The error keeps the original exception as its cause.
- The object does not satisfy `OvidPlugin`.
- The `id` of the object is not the entry-point name.
- The `api_version` of the object is not `1`.
