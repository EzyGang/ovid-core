from collections.abc import Mapping, Sequence

from pydantic import JsonValue, SecretStr, ValidationError
from pydantic_core import to_json, to_jsonable_python

from ovid_core.errors import CredentialError
from ovid_core.models import BaseModel


type _TokenValue = SecretStr | JsonValue | Mapping[str, _TokenValue] | Sequence[_TokenValue]


class TokenCodec[Tokens: BaseModel]:
    """Convert tokens to JSON text and back. The text contains the secrets, so encrypt it before you store it."""

    def __init__(self, token_type: type[Tokens], *, error: type[CredentialError] = CredentialError) -> None:
        self._token_type = token_type
        self._error = error

    def encode(self, tokens: Tokens, /) -> str:
        return to_json(_build_clear_record(tokens)).decode()

    def decode(self, serialized: str, /) -> Tokens:
        try:
            return self._token_type.model_validate_json(serialized)
        except ValidationError:
            # The cause contains the text with its secrets.
            raise self._error('Stored credentials are invalid') from None


def _build_clear_record(tokens: BaseModel) -> dict[str, JsonValue]:
    return to_jsonable_python({name: _reveal_secrets(value) for name, value in tokens.model_dump().items()})


def _reveal_secrets(value: _TokenValue) -> _TokenValue:
    if isinstance(value, SecretStr):
        return value.get_secret_value()
    if isinstance(value, dict):
        return {name: _reveal_secrets(item) for name, item in value.items()}
    if isinstance(value, list | tuple):
        return [_reveal_secrets(item) for item in value]

    return value
