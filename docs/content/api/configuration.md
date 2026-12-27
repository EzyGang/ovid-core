# Models and configuration

## Shared model bases

Import from `ovid_core.models`.

| Symbol | Contract |
| --- | --- |
| `BaseModel` | Pydantic model base with `extra='forbid'` and `frozen=True`. All structured Ovid DTOs inherit it. |
| `BaseRootModel[Root]` | Frozen Pydantic `RootModel` base used for scalar domain values such as run and conversation IDs. |

## Configuration models

Import from `ovid_core.config`.

### `ConfigName`

`Annotated[str, StringConstraints(min_length=1)]`. It is the key type for named model, route, credential, and plugin mappings.

### `ModelConfig`

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `provider` | `str` | required | Non-empty Pydantic AI provider name. |
| `model` | `str` | required | Non-empty provider model name. |
| `aliases` | `tuple[str, ...]` | `()` | Additional names accepted by `ModelRouter`. |
| `concurrency_limit` | `int \| None` | `None` | Per-model request concurrency. The minimum value is 1. |
| `settings` | `dict[str, JsonValue]` | `{}` | Model settings that the adapter sends to Pydantic AI. |
| `image_input` | `bool \| None` | `None` | Sets `ModelCapabilities.image_input`. `None` uses the model profile. Set it when the profile is wrong for a model. |

Provider and model remain separate in configuration. `DefaultModelFactory` joins them only during model construction.

## Provider and model options

`get_available_model_options()` is exported from `ovid_core`. It returns a versioned
`ModelSelectionOptions` DTO containing providers, each provider's models, and reasoning-effort
options:

```python
from ovid_core import get_available_model_options

options = get_available_model_options()
payload = options.model_dump(mode='json')
```

Consumers can serialize the payload directly through HTTP, stdio, or another application API.
Pass application-specific `KnownModel` values through `additional_models` when a custom model
factory adds providers beyond Pydantic AI's known-model catalog.

`rejected` contains the IDs of the connected providers that rejected their saved login.
`ProviderRegistry.get_model_options()` sets this field, and its default is `()`.

`ModelProviderOption.accepts_unlisted` tells whether an application can use a model name that `models` does not contain.
It is `True` for the catalog of an API key provider, because a new model can be missing there.
The provider then accepts or rejects the name.
The default is `False`, which the subscription providers use because they load the list from the provider.

### `RouteConfig`

`models: tuple[str, ...]` is a non-empty ordered list of configured model names or aliases. The order is the fallback order.

### `RunPolicyConfig`

A domain-neutral configuration section for final Ovid configuration.

| Field | Type | Default |
| --- | --- | --- |
| `request_limit` | `int \| None` (at least 1) | `None` |
| `tool_call_limit` | `int \| None` (at least 1) | `None` |
| `timeout_seconds` | positive `float \| None` | `None` |

This configuration value is distinct from the richer runtime `AgentRunPolicy` used by `AgentDefinition`.

### `PluginConfig`

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `enabled` | `bool` | `True` | `False` disables the plugin. Ovid Core does not import a disabled plugin. |
| `config` | `dict[str, JsonValue]` | `{}` | JSON configuration that the `config_model` of the plugin validates. |
| `contributions` | `tuple[str, ...] \| None` | `None` | The capability IDs to use. `None` selects all capabilities of the plugin. |

`PluginHost.activate()` reads `OvidConfig.plugins` and `OvidConfig.plugin_allowlist` to enable and activate plugins.
A plugin without a `PluginConfig` entry is not enabled.
For the enable rules and the activation steps, see [Plugins](plugins.md#enable-plugins).

### `CapabilitySpecConfig`

A capability spec tells `AgentFactory` to build one capability from configuration.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `type` | `ConfigName` | required | The serialization name of the capability type. |
| `args` | `dict[str, JsonValue]` | `{}` | The keyword arguments of the `from_spec` constructor of the type. |

A plain string is the short form of a spec without arguments.
Thus `'acme.tools.notebook'` and `{'type': 'acme.tools.notebook'}` are the same spec.

An argument value `{'credential': '<name>'}` is a credential reference.
The name is a key of `OvidConfig.credentials`.
`AgentFactory` resolves the reference to a `SecretStr` before it calls `from_spec`.
The resolution applies only to a top-level argument value with the single key `credential` and a string value.
Other values go to `from_spec` without a change.

```python
from ovid_core.config import OvidConfig

config = OvidConfig.model_validate(
    {
        'credentials': {'jira': {'kind': 'environment', 'variable': 'JIRA_TOKEN'}},
        'capabilities': [
            {'type': 'request_budget', 'args': {'requests': 40}},
            {'type': 'jira.tickets', 'args': {'project': 'OPS', 'token': {'credential': 'jira'}}},
            'acme.tools.notebook',
        ],
    }
)
```

Configuration arguments are trusted input.
Ovid Core does not check them against a schema.
The capability type must reject argument values that are not valid.
For the type registry, the build rules, and the errors, see [Capabilities from configuration](extensions.md#capabilities-from-configuration).

### `OvidConfig`

The final configuration accepted by core.

| Field | Type | Default |
| --- | --- | --- |
| `schema_version` | `Literal[1]` | `1` |
| `models` | `dict[ConfigName, ModelConfig]` | `{}` |
| `routes` | `dict[ConfigName, RouteConfig]` | `{}` |
| `credentials` | `dict[ConfigName, CredentialRef]` | `{}` |
| `mcp_servers` | `tuple[MCPServerConfig, ...]` | `()` |
| `capabilities` | `tuple[CapabilitySpecConfig, ...]` | `()` |
| `run_policy` | `RunPolicyConfig` | `RunPolicyConfig()` |
| `plugins` | `dict[ConfigName, PluginConfig]` | `{}` |
| `plugin_allowlist` | `tuple[str, ...] \| None` | `None` |

`plugin_allowlist` is `None` or a tuple of plugin IDs.
With a tuple, activation of an enabled plugin that is not in the tuple raises `PluginError`.

Core accepts one final `OvidConfig`. The consuming application owns:

- file and remote-source I/O
- TOML, JSON, YAML, or other parsing
- environment mapping
- merging and source precedence
- profile selection
- source provenance and error presentation.

Validate the application-produced mapping with Pydantic:

```python
from ovid_core.config import OvidConfig

config_data = load_application_config()
config = OvidConfig.model_validate(config_data)
```

An application can embed the contract in its own settings model:

```python
from pydantic import BaseModel

from ovid_core.config import OvidConfig


class ApplicationSettings(BaseModel):
    ovid: OvidConfig
    database_url: str
```

Parse and merge all application sources before model validation. Pass `settings.ovid` to `AgentFactory`.

## Schema migration

Import from `ovid_core.config`.

- `CURRENT_CONFIG_SCHEMA_VERSION = 1`
- `ConfigMigration = Callable[[dict[str, JsonValue]], Mapping[str, JsonValue]]`

A migration receives its own mutable copy. It must return data whose `schema_version` is exactly one greater than the input version.

```text
def migrate_config(
    data: Mapping[str, JsonValue],
    *,
    migrations: Mapping[int, ConfigMigration] | None = None,
) -> dict[str, JsonValue]
```

Call `migrate_config` after application parsing and before `OvidConfig.model_validate`:

```python
from ovid_core.config import OvidConfig, migrate_config

parsed = load_application_config()
migrated = migrate_config(parsed, migrations=application_migrations)
config = OvidConfig.model_validate(migrated)
```

The function copies the source mapping before migration. It raises `ConfigurationError` for:

- a non-integer schema version
- a future schema version
- a missing migration step
- a migration that does not advance exactly one version.

Applications provide migrations explicitly. Core does not discover migration functions or configuration sources.

## Validation errors

`OvidConfig.model_validate` raises Pydantic `ValidationError` for invalid final data. The application owns source labels and user-facing error envelopes.

Pydantic structured errors include rejected input unless the caller excludes it. Omit input and context before logging untrusted configuration:

```python
issues = error.errors(
    include_url=False,
    include_context=False,
    include_input=False,
)
```
