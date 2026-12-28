from abc import abstractmethod
from typing import Protocol

from pydantic import JsonValue, SecretStr

from ovid_core.config.models import PluginConfig
from ovid_core.errors import PluginSecretError
from ovid_core.plugins.models import OvidPlugin


class SecretLookup(Protocol):
    """The part of a secret store that `resolve_secret_fields` needs."""

    @abstractmethod
    def get(self, name: str) -> SecretStr | None: ...


def get_secret_fields(plugin: OvidPlugin) -> tuple[str, ...]:
    """Return the top-level `SecretStr` and `SecretStr | None` fields. Pydantic marks them in the JSON schema."""
    if plugin.config_model is None:
        return ()
    properties = plugin.config_model.model_json_schema().get('properties', {})
    return tuple(
        key
        for key, schema in properties.items()
        if any(
            branch.get('writeOnly') is True and branch.get('format') == 'password'
            for branch in (schema, *schema.get('anyOf', ()))
        )
    )


def get_secret_reference(value: JsonValue) -> str | None:
    """Return the name in a value such as `{"secret": "jira.token"}`, which stands for a secret in a store."""
    if isinstance(value, dict) and isinstance(name := value.get('secret'), str):
        return name
    return None


def resolve_secret_fields(config: PluginConfig, fields: tuple[str, ...], secrets: SecretLookup) -> PluginConfig:
    """Replace each secret reference in `fields` with its value. A field with a plain value stays the same."""
    values: dict[str, JsonValue] = {}
    for field in fields:
        name = get_secret_reference(config.config.get(field))
        if name is None:
            continue
        secret = secrets.get(name)
        if secret is None:
            raise PluginSecretError(name=name, field=field)
        values[field] = secret.get_secret_value()

    return config.model_copy(update={'config': {**config.config, **values}})
