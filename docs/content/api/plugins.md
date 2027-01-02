# Plugins

An Ovid plugin is a Python distribution that declares an entry point in the `ovid_core.plugins.v1` group.
Import the plugin contracts from `ovid_core.plugins`.

Plugin code is trusted executable code.
Discovery reads only distribution metadata.
Loading imports the plugin module.
Ovid Core activates a plugin only when the application calls `PluginHost.activate()` and the configuration enables that plugin.

## Declare a plugin

Add one entry point to the `pyproject.toml` file of the plugin distribution.
The entry-point name is the plugin ID.
The entry-point value names a module attribute that holds the plugin object.

```toml
[project]
name = "acme-ovid-tools"
version = "1.2.0"
dependencies = ["ovid-core>=0.3.0"]

[project.entry-points."ovid_core.plugins.v1"]
"acme.tools" = "acme_ovid_tools.plugin:plugin"
```

Use a namespaced plugin ID.
Entry-point names share one global namespace across all installed distributions.
Require the minimum version of `ovid-core` that the plugin needs, and no maximum version.
For the reason, see [Plugin API v1](#plugin-api-v1).

## Plugin object

The plugin object satisfies the `OvidPlugin` protocol:

| Member | Type | Meaning |
| --- | --- | --- |
| `id` | `str` | The plugin ID. It must equal the entry-point name. |
| `version` | `str` | The plugin version. |
| `api_version` | `Literal[1]` | The plugin API version. Ovid Core supports version `1`. |
| `config_model` | `type[BaseModel] \| None` | The model of the plugin configuration, or `None`. |
| `register(registrar)` | `None \| Awaitable[None]` | Registers contributions in a `ScopedPluginRegistrar`. |

```python
from pathlib import Path
from typing import Literal

from ovid_core.capabilities.base import BaseCapability
from ovid_core.models import BaseModel
from ovid_core.plugins import ScopedPluginRegistrar


class AcmeToolsConfig(BaseModel):
    project: str


class AcmeToolsPlugin:
    id = 'acme.tools'
    version = '1.2.0'
    api_version: Literal[1] = 1
    config_model = AcmeToolsConfig

    def register(self, registrar: ScopedPluginRegistrar) -> None:
        registrar.register_capability(BaseCapability(id='acme.tools.search', contributions=search_contributions()))
        registrar.register_capability(IssueCapabilityFactory(id='acme.tools.issues'))
        registrar.register_skills(Path(__file__).parent / 'skills')
        registrar.register_startup_callback(connect)
        registrar.register_shutdown_callback(disconnect)


plugin = AcmeToolsPlugin()
```

The factory signatures are in [Explicit plugin factories](extensions.md#explicit-plugin-factories).

## Plugin API v1

The plugin API v1 is the list of names that a plugin can use safely with later releases of `ovid-core`.
Import each name from the module in this table:

| Module | Names |
| --- | --- |
| `ovid_core.capabilities.base` | `BaseCapability`, `CapabilityContributions` |
| `ovid_core.errors` | `ToolExecutionError` |
| `ovid_core.hooks` | `BaseToolHook`, `Deny`, `Proceed`, `RequireApproval`, `ToolCall`, `ToolCallSource`, `ToolDecision` |
| `ovid_core.models` | `BaseModel` |
| `ovid_core.plugins` | `CapabilityFactory`, `OvidPlugin`, `PluginActivationContext`, `ScopedPluginRegistrar`, `ServiceCapability` |
| `ovid_core.read` | `FormatHandler`, `Resource`, `ResourceBacking`, `ResourceErrorKind`, `ResourceLimits`, `ResourceReadError`, `ResourceReadTier`, `ResourceRequest`, `ResourceSelectors`, `ResourceSource`, `ResourceSpec`, `SchemeHandler` |
| `ovid_core.runtime` | `ConversationId`, `RunContext`, `RunId` |
| `ovid_core.services` | `AgentServiceKey`, `AgentServiceRef`, `AgentServiceRequirement`, `AgentServices` |
| `ovid_core.tools.access` | `CallAccess`, `CommandAccess`, `PathAccess`, `ResourceAccess` |
| `ovid_core.tools.base` | `BaseTool`, `EnqueuePriority`, `ToolExecutionContext`, `ToolPresentation` |
| `ovid_core.tools.models` | `ToolApproval`, `ToolEffect`, `ToolResult` |
| `ovid_core.workspace_root` | `WORKSPACE_ROOT_SERVICE_KEY`, `WorkspaceRoot` |

These members of the listed classes are not part of the plugin API:

| Class | Members |
| --- | --- |
| `AgentServices` | `__init__`, `bindings`, `get_binding`, `validate` |
| `BaseCapability` | `build_descriptor` |
| `BaseTool` | `build_descriptor` |
| `CallAccess` | `validate_complete` |
| `CapabilityContributions` | `toolsets` |
| `ScopedPluginRegistrar` | `__init__`, `commit`, `register_service_configurator`, `register_service_provider`, `register_session_hooks` |
| `ServiceCapability` | `build_descriptor` |

All names outside the list can change in each release.
This is also true for the type of a listed field or parameter when that type is not in the list.
These items are not part of the plugin API v1:

- Session hooks, toolsets, service configurators, service providers, and scheme handlers with the `file` backing.
- The texts of errors and tool results.
- The Python modules of `ovid_native`.

A release of `ovid-core` can make these changes to the list:

- It can add a name.
- It can add a field or a parameter with a default.

A release does not make these changes to the list:

- It does not remove or rename a name, a field, a method, or a parameter.
- It does not make an optional field or parameter required.
- It does not add an abstract method, or a member of the `OvidPlugin` protocol.
- It does not pass new arguments to a method that a plugin implements.

A new field can come before an existing field, so give the fields of a class by name.

A change that breaks these rules needs the entry point group `ovid_core.plugins.v2`.
Ovid then loads v1 and v2 plugins next to each other for a time that the release notes give.

A plugin requires a minimum version of `ovid-core` and no maximum version.
The API version of the plugin decides whether Ovid Core can load it.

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
| `compatible` | `bool` | `True` when the installed `ovid-core` version satisfies the requirement without its maximum version. |
| `reason` | `str \| None` | A readable explanation when the entry is incompatible. |

## Version gate

Discovery checks the `Requires-Dist: ovid-core` metadata of the distribution before any import.
It compares the specifier with the installed `ovid-core` version.
The check uses these rules:

- A requirement with an environment marker that does not apply is ignored.
- Extras on the `ovid-core` requirement do not change the check.
- A distribution without an `ovid-core` requirement is compatible.
- A maximum version, such as `<0.4`, is ignored. `~=0.3.1` counts as `>=0.3.1`. The `api_version` of the plugin tells whether Ovid Core supports it.
- A package installer still applies the maximum version, so do not declare one.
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

## Register contributions

`PluginHost.activate()` gives each plugin its own `ScopedPluginRegistrar`.
The registrar has these methods:

| Method | Contribution |
| --- | --- |
| `register_capability(capability)` | A `BaseCapability` instance, or a `CapabilityFactory` that builds one capability from a `PluginActivationContext`. |
| `register_capability_type(capability_type)` | A `BaseCapability` subclass that configuration can build from a `CapabilitySpecConfig`. |
| `register_skills(path)` | A trusted skill directory. |
| `register_service_provider(id=..., factory=...)` | A service provider factory. |
| `register_service_configurator(id=..., provider_id=..., factory=...)` | A service configurator factory for one provider. |
| `register_session_hooks(*hooks)` | One or more [session hooks](sessions.md#plugin-session-hooks). The server limits the time of each call. A hook can only [remove the limit of its run ends](sessions.md#run-ends). |
| `register_resource_scheme(handler)` | A [scheme handler](../guides/read-resources.md#scheme-handlers) for the `read` tool. |
| `register_content_format(handler)` | A [format handler](../guides/read-resources.md#format-handlers) for the `read` tool. |
| `register_startup_callback(callback)` | An async callback that runs after all enabled plugins register. |
| `register_shutdown_callback(callback)` | An async callback that runs when the activation ends. |

Every capability, service provider, and service configurator ID must start with `<plugin_id>.`.
For example, the `jira` plugin can register `jira.search`, but not `search` or `confluence.search`.
The registrar raises `PluginError` with `phase='register'` for an ID outside that namespace.
A capability factory must build a capability with its own registered ID.

The ID of each scheme handler and each format handler must also start with `<plugin_id>.`.
The scheme name and the format keys do not need the prefix.
For example, the `acme` plugin can register the handler `acme.pr` for the short scheme `pr`, so the model reads `pr://123`.
A plugin cannot register the schemes `file`, `skill`, `http`, and `https`, because Ovid Core reserves them.
The registrar raises `PluginError` with `phase='register'` for a handler ID outside the namespace or for a reserved scheme.
Two handlers for one scheme, media type, or extension make agent construction fail, unless the application selects one handler.
For this rule, see [Handler conflicts](../guides/read-resources.md#handler-conflicts).

A capability type must declare a serialization name, and the name must start with `<plugin_id>.`.
For example, the `jira` plugin can register a type with the name `jira.tickets`.
The registrar raises `PluginError` with `phase='register'` for a type without a name or with a name outside that namespace.
A `ServiceCapability` subclass opts in the same way.
For the opt-in contract, see [Capabilities from configuration](extensions.md#capabilities-from-configuration).

A plugin that ships a Pydantic AI capability wraps it with `wrap_pydantic_ai_capability()` before it registers it.
The capability hooks in `CapabilityContributions.hooks` apply only to the tools of that capability.
To see every tool call of the agent, the plugin capability puts its hooks in `CapabilityContributions.agent_hooks`.

The registrar keeps all registrations in a buffer.
The host commits the buffer only when `register` returns without an exception.
Thus a plugin that fails during registration contributes nothing.

Each factory receives a `PluginActivationContext` with the validated configuration of its own plugin.
This is also true when the application builds the context itself.

## Enable plugins

The application gives the final `OvidConfig` to `PluginHost.activate()`.
These fields control activation:

- `OvidConfig.plugins` maps a plugin ID to a `PluginConfig`.
- A plugin without a `PluginConfig` entry is not enabled.
- `PluginConfig(enabled=False)` disables a plugin. Ovid Core does not import it.
- `OvidConfig.plugin_allowlist` is `None` or a tuple of plugin IDs. An enabled plugin must be in a tuple allowlist.
- `PluginConfig.config` is the JSON configuration. The `config_model` of the plugin validates it. A top-level `SecretStr` field is a secret, and [Plugin secrets](#plugin-secrets) describes how an application keeps its value in a secret store.
- `PluginConfig.contributions` is `None` or a tuple of capability IDs. `None` selects all capabilities of the plugin.

```python
from ovid_core.config import OvidConfig, PluginConfig

config = OvidConfig(
    plugins={
        'jira': PluginConfig(config={'project': 'OPS'}, contributions=('jira.search',)),
        'confluence': PluginConfig(enabled=False),
    },
    plugin_allowlist=('jira', 'confluence'),
)
```

### Plugin secrets

A configuration can name a secret instead of its value, for example `{'token': {'secret': 'jira.token'}}`.
Ovid Core has no secret store. Your store needs one method, `get(name)`, which returns a `SecretStr` or `None`:

```python
from ovid_core.plugins import discover_plugins, get_secret_fields, load_plugin, resolve_secret_fields

entry = discover_plugins().get('jira')
assert entry is not None
fields = get_secret_fields(load_plugin(entry))
resolved = resolve_secret_fields(plugin_config, fields, secret_store)
```

- `get_secret_fields(plugin)` returns the top-level fields with the type `SecretStr` or `SecretStr | None`.
- `resolve_secret_fields(config, fields, secrets)` returns a `PluginConfig` with the values. A field with a plain value stays the same.
- `get_secret_reference(value)` returns the name in a reference, or `None` for a plain value.

A reference to a missing secret raises `PluginSecretError` with the `name` and the `field`.

## Activate plugins

`PluginHost.activate(config, catalog, strict=False)` is an async context manager.
It takes the `PluginCatalog` from `discover_plugins()`.

A plugin that cannot load, register, or start does not stop the other plugins.
The host logs its error with the `ovid_core.plugins.host` logger and puts it in `failures`.
With `strict=True`, the first error stops the started plugins and `activate` raises it.

```python
from ovid_core.plugins import PluginHost, discover_plugins

async with PluginHost.activate(config, discover_plugins()) as plugins:
    capabilities = plugins.build_capabilities(services=services)
    skill_directories = plugins.skill_directories
    factories = plugins.registrar.select_service_factories(providers=('jira.store',))
```

Activation does these steps in this sequence:

1. It checks every enabled plugin against the allowlist and the catalog. It does this before it imports a plugin.
2. It loads each enabled plugin with `load_plugin()` in the order of `OvidConfig.plugins`.
3. It validates the plugin configuration with `config_model`.
4. It calls `register` and awaits the result if `register` is async.
5. It checks the registrations and applies `PluginConfig.contributions`.
6. After all plugins register, it runs the startup callbacks of each plugin in plugin order. Then it commits the registrations of the plugin into `PluginHost.registrar`.

`PluginHost` exposes these members:

| Member | Meaning |
| --- | --- |
| `build_capabilities(services=...)` | Builds the selected capabilities in plugin order and registration order. It checks the `requirements` of each capability against `services`. |
| `capability_ids` | The IDs of the selected capabilities. |
| `capability_plugins` | A mapping from the ID of each selected capability to the ID of its plugin. |
| `service_configurator_ids` | The IDs of the service configurators of all enabled plugins, in plugin order and registration order. |
| `capability_types` | The capability types of all enabled plugins, in plugin order and registration order. |
| `skill_directories` | The skill directories of all enabled plugins, in plugin order. |
| `session_hooks` | The session hooks of all enabled plugins, in plugin order and registration order. |
| `resource_schemes` | The scheme handlers of all enabled plugins, in plugin order and registration order. |
| `content_formats` | The format handlers of all enabled plugins, in plugin order and registration order. |
| `registrar` | The `PluginRegistrar` that holds the committed factories with their namespaced IDs. |
| `failures` | A mapping from the ID of each plugin that is off after an error to its `PluginError`. |

Give the capabilities to `AgentDefinition.capabilities`.
Give the skill directories to `SkillLibraryConfig`.
Give the resource handlers to the `resource_schemes` and `content_formats` arguments of `AgentFactory`.
Give the capability types to the `capability_types` argument of `AgentFactory`.
Then `OvidConfig.capabilities` can name them.
`PluginConfig.contributions` does not select capability types.

## Lifecycle

The host starts the plugins in plugin order.
When the `async with` block ends, the host runs the shutdown callbacks in reverse plugin order.
In one plugin, startup callbacks run in registration order and shutdown callbacks run in reverse registration order.

A plugin is started when all its startup callbacks complete.
If a startup callback fails, the host does not run the shutdown callbacks of that plugin.
With `strict=True`, it then runs the shutdown callbacks of the started plugins in reverse order.
If a shutdown callback fails, the host continues with the other shutdown callbacks and then raises the error.

## Errors

`PluginHost.failures` and `PluginHost.activate(strict=True)` give a `PluginError` with `plugin_id` and `phase`.
`PluginHost.build_capabilities()` and the service factories of a plugin raise the same error.

| Phase | Condition |
| --- | --- |
| `'load'` | The plugin is not in the allowlist, is not installed, or `load_plugin()` fails. |
| `'config'` | The configuration is not valid, the plugin accepts no configuration, or `contributions` names an unknown capability. The message names the fields. |
| `'register'` | `register` raises an exception, an ID or a capability type name is outside the plugin namespace, a capability type has no serialization name, a plugin registers a reserved scheme, or an ID is a duplicate. |
| `'startup'` | A startup callback raises an exception. |
| `'build'` | A capability factory, a service provider factory, or a service configurator raises an exception, a service or its API version is missing, or a service does not have a required feature. The message contains the text of the original error. |
| `'shutdown'` | A shutdown callback raises an exception. |

Each error keeps the original exception as its cause.
A `'build'` error comes after the start of the plugins.
To continue, an application activates the plugins again without the plugin that `plugin_id` names.

## Stable IDs and collisions

Plugin capability IDs are part of stored data.
Deferred-loading history and the `capability_id` of each deferred tool refer to them.
Keep the IDs of a plugin stable across releases.

Ovid Core does not add a prefix to tool wire names.
When two plugins contribute the same tool ID, agent construction raises `ExtensionCollisionError`.
When two plugins contribute the same tool wire name, the agent run raises `ExtensionCollisionError`.
Each message names the two capabilities, and each capability ID starts with its plugin ID.
To resolve the collision, disable one plugin or remove one capability with `PluginConfig.contributions`.
A collision with an `ovid-native` tool can also be resolved with the `wire_names` field of the native capability.
There is no override path.

## Service capabilities

`ServiceCapability[Deps, Service]` is an abstract `BaseCapability` that uses one agent service.
A subclass implements these methods:

| Method | Meaning |
| --- | --- |
| `_get_service_ref()` | Returns the `AgentServiceRef` of the service. The reference holds the key and the binding name. |
| `_get_required_features()` | Returns the service features that the capability needs. |
| `_contribute(service)` | Returns the `CapabilityContributions` for the resolved service. |

The base class builds `requirements` from the reference and the features.
Before binding, `contributions` is empty.
`bind(services)` validates the requirement, resolves the service, and returns a copy with the contributions of `_contribute`.

```python
from dataclasses import dataclass

from ovid_core.capabilities.base import CapabilityContributions
from ovid_core.plugins import ServiceCapability
from ovid_core.services import AgentServiceKey, AgentServiceRef

NOTEBOOK_KEY = AgentServiceKey(id='acme.notebook', api_version=1, value_type=Notebook)


@dataclass(frozen=True, slots=True, kw_only=True)
class NotebookCapability[Deps](ServiceCapability[Deps, Notebook]):
    id: str = 'acme.tools.notebook'
    notebook: str = 'default'

    def _get_service_ref(self) -> AgentServiceRef[Notebook]:
        return AgentServiceRef(key=NOTEBOOK_KEY, name=self.notebook)

    def _get_required_features(self) -> frozenset[str]:
        return frozenset({'read'})

    def _contribute(self, service: Notebook, /) -> CapabilityContributions[Deps]:
        return CapabilityContributions(tools=(NotebookReadTool(service),))
```
