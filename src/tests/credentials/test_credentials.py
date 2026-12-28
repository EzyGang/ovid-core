import os
from pathlib import Path

import pytest
from pydantic import SecretStr, TypeAdapter, ValidationError
from pydantic_ai.exceptions import UserError
from pydantic_ai.providers import infer_provider_class
from pytest_mock import MockerFixture

from ovid_core import CredentialError
from ovid_core.adapters.pydantic_ai import get_known_models
from ovid_core.credentials import (
    MODEL_KEY_VARIABLES,
    PROVIDER_SECRET_VARIABLES,
    SECRET_VARIABLES,
    CallbackCredentialRef,
    CredentialRef,
    CredentialResolver,
    EnvironmentCredentialRef,
    EnvironmentCredentialResolver,
    FileCredentialRef,
    NamedCredentialRef,
    StoreCredentialRef,
)


_CREDENTIAL_ADAPTER = TypeAdapter(CredentialRef)
_SECRET_ADAPTER = TypeAdapter(SecretStr)


def test_all_credential_references_are_typed_and_redacted(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.dict(os.environ, {'HOME': str(tmp_path), 'USERPROFILE': str(tmp_path)})
    references = (
        EnvironmentCredentialRef(variable='OVID_TOKEN'),
        NamedCredentialRef(name='shared'),
        FileCredentialRef(path='~/token'),
        CallbackCredentialRef(callback='refresh-token'),
        StoreCredentialRef(store='system', name='account'),
    )

    restored = tuple(_CREDENTIAL_ADAPTER.validate_json(_CREDENTIAL_ADAPTER.dump_json(item)) for item in references)

    assert restored == references
    assert references[2].path == tmp_path / 'token'
    assert all('secret-value' not in repr(item) for item in references)
    with pytest.raises(ValidationError):
        _CREDENTIAL_ADAPTER.validate_python({'kind': 'unknown', 'name': 'value'})


@pytest.mark.asyncio
async def test_environment_resolver_returns_secret_without_disclosing_it(mocker: MockerFixture) -> None:
    mocker.patch.dict(os.environ, {'OVID_TEST_TOKEN': 'secret-value'})
    resolver: CredentialResolver = EnvironmentCredentialResolver()

    secret = await resolver.resolve(EnvironmentCredentialRef(variable='OVID_TEST_TOKEN'))

    assert secret.get_secret_value() == 'secret-value'
    assert 'secret-value' not in str(secret)
    assert 'secret-value' not in repr(secret)
    assert b'secret-value' not in _SECRET_ADAPTER.dump_json(secret)


@pytest.mark.asyncio
async def test_environment_resolver_reports_missing_and_unsupported_references() -> None:
    resolver = EnvironmentCredentialResolver({})

    with pytest.raises(CredentialError, match='is not set') as missing:
        await resolver.resolve(EnvironmentCredentialRef(variable='MISSING_TOKEN'))
    with pytest.raises(CredentialError, match='does not support') as unsupported:
        await resolver.resolve(NamedCredentialRef(name='shared'))

    assert 'secret-value' not in repr(missing.value)
    assert 'secret-value' not in repr(unsupported.value)


def test_each_provider_of_the_catalog_names_its_secret_variables() -> None:
    providers = {model.provider for model in get_known_models()} - {'test'}

    assert providers - PROVIDER_SECRET_VARIABLES.keys() == set()
    assert all(PROVIDER_SECRET_VARIABLES.values())


@pytest.mark.parametrize('provider', ('anthropic', 'cohere', 'groq', 'huggingface', 'mistral', 'xai', 'zai'))
def test_the_secret_variables_contain_each_key_that_a_provider_reads(provider: str, mocker: MockerFixture) -> None:
    getenv = mocker.patch('os.getenv', side_effect=lambda name, default=None: default)

    with pytest.raises(UserError):
        infer_provider_class(provider)()

    keys = {call.args[0] for call in getenv.call_args_list if call.args[0].endswith(('KEY', 'TOKEN'))}
    assert keys
    assert keys <= set(PROVIDER_SECRET_VARIABLES[provider])


def test_a_command_keeps_the_variables_that_other_tools_need() -> None:
    kept = SECRET_VARIABLES - MODEL_KEY_VARIABLES

    assert {'AWS_SECRET_ACCESS_KEY', 'CLOUDFLARE_API_TOKEN', 'GITHUB_TOKEN'} <= kept
    assert {'OPENAI_API_KEY', 'AWS_BEARER_TOKEN_BEDROCK', 'HF_TOKEN'} <= MODEL_KEY_VARIABLES
