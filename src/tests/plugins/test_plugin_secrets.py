from dataclasses import replace

import pytest
from pydantic import Field, SecretStr

from ovid_core.config import PluginConfig
from ovid_core.errors import PluginSecretError
from ovid_core.models import BaseModel
from ovid_core.plugins import get_secret_fields, get_secret_reference, resolve_secret_fields
from tests.support.plugin_consumer import RecordingPlugin


class TrackerConfig(BaseModel):
    token: SecretStr
    backup: SecretStr | None = None
    renamed: SecretStr | None = Field(default=None, alias='spare')
    project: str = 'OPS'


PLUGIN = RecordingPlugin(id='jira', events=[], config_model=TrackerConfig)


def test_secret_fields_follow_the_types_of_the_configuration() -> None:
    assert get_secret_fields(PLUGIN) == ('token', 'backup', 'spare')
    assert get_secret_fields(replace(PLUGIN, config_model=None)) == ()


def test_references_get_their_values_and_plain_values_stay() -> None:
    config = PluginConfig(
        config={'token': {'secret': 'jira.token', 'hint': '…1234'}, 'backup': 'plain', 'project': 'SEC'}
    )

    resolved = resolve_secret_fields(config, get_secret_fields(PLUGIN), {'jira.token': SecretStr('value-1234')})

    assert resolved.config == {'token': 'value-1234', 'backup': 'plain', 'project': 'SEC'}
    assert get_secret_reference(config.config['token']) == 'jira.token'


def test_a_missing_secret_names_its_field() -> None:
    config = PluginConfig(config={'token': {'secret': 'jira.token'}})

    with pytest.raises(
        PluginSecretError, match="The secret 'jira.token' of the plugin field 'token' is missing"
    ) as error:
        resolve_secret_fields(config, ('token',), {})

    assert (error.value.name, error.value.field) == ('jira.token', 'token')
