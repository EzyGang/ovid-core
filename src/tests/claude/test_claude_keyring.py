from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from ovid_core.claude import ClaudeAuth, KeyringClaudeTokenStore
from ovid_core.errors import ClaudeAuthError
from tests.support.helpers import make_claude_tokens


@pytest.fixture
def keyring_values(mocker: MockerFixture, tmp_path: Path) -> dict[tuple[str, str], str]:
    values: dict[tuple[str, str], str] = {}
    mocker.patch('ovid_core.oauth.keyring.Path.home', return_value=tmp_path)
    mocker.patch('keyring.get_password', side_effect=lambda service, account: values.get((service, account)))
    mocker.patch(
        'keyring.set_password',
        side_effect=lambda service, account, value: values.__setitem__((service, account), value),
    )
    return values


async def test_keyring_store_keeps_the_tokens_under_the_default_account(
    keyring_values: dict[tuple[str, str], str],
) -> None:
    tokens = make_claude_tokens()

    await KeyringClaudeTokenStore().save(tokens)

    assert await KeyringClaudeTokenStore().load() == tokens
    assert list(keyring_values) == [('ovid-core.claude', 'default')]


async def test_persistent_auth_reads_the_claude_keyring_record(keyring_values: dict[tuple[str, str], str]) -> None:
    await KeyringClaudeTokenStore(service='test', account='user').save(make_claude_tokens())

    async with ClaudeAuth.create_persistent(service='test', account='user') as auth:
        assert (await auth._request_tokens()).account_id == 'account-1'
    async with ClaudeAuth.create_persistent() as auth:
        with pytest.raises(ClaudeAuthError, match='authentication is required'):
            await auth._request_tokens()
