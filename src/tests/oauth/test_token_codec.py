from traceback import format_exception

import pytest
from pydantic import SecretStr

from ovid_core.errors import AuthenticationError, CredentialError
from ovid_core.models import BaseModel
from ovid_core.oauth import TokenCodec


class _Client(BaseModel):
    secret: SecretStr | None


class _Tokens(BaseModel):
    access_token: SecretStr
    client: _Client
    old_tokens: tuple[SecretStr, ...] = ()
    expires_at: float | None = None


def test_the_text_contains_each_secret_and_decodes_to_equal_tokens() -> None:
    codec = TokenCodec(_Tokens)
    tokens = _Tokens(
        access_token=SecretStr('access'), client=_Client(secret=SecretStr('Zoë')), old_tokens=(SecretStr('old'),)
    )

    text = codec.encode(tokens)

    assert text == '{"access_token":"access","client":{"secret":"Zoë"},"old_tokens":["old"],"expires_at":null}'
    assert codec.decode(text) == tokens


@pytest.mark.parametrize('error_type', [CredentialError, AuthenticationError])
def test_a_text_that_is_not_valid_raises_the_error_without_the_text(error_type: type[CredentialError]) -> None:
    text = '{"access_token":"backend-secret"}'

    with pytest.raises(error_type, match='Stored credentials are invalid') as error:
        TokenCodec(_Tokens, error=error_type).decode(text)

    assert 'backend-secret' not in ''.join(format_exception(error.value))
