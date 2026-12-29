from pathlib import Path

import pytest
from pytest_mock import MockerFixture


@pytest.fixture
def keyring_values(mocker: MockerFixture, tmp_path: Path) -> dict[tuple[str, str], str]:
    """Replace the system keyring by a dictionary, and keep its lock files in the test directory."""
    values: dict[tuple[str, str], str] = {}
    mocker.patch('ovid_core.oauth.keyring.Path.home', return_value=tmp_path)
    mocker.patch('keyring.get_password', side_effect=lambda service, account: values.get((service, account)))
    mocker.patch(
        'keyring.set_password',
        side_effect=lambda service, account, value: values.__setitem__((service, account), value),
    )
    return values
