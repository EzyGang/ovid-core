import base64
import binascii

from pydantic import JsonValue, SecretStr, TypeAdapter, ValidationError

from ovid_core.errors import CodexAuthError


_JSON_OBJECT_ADAPTER = TypeAdapter(dict[str, JsonValue])


def decode_jwt_claims(token: SecretStr) -> dict[str, JsonValue]:
    try:
        payload = token.get_secret_value().split('.')[1]
        decoded = base64.urlsafe_b64decode(f'{payload}{"=" * (-len(payload) % 4)}')

        return _JSON_OBJECT_ADAPTER.validate_json(decoded)
    except binascii.Error, IndexError, ValueError, ValidationError:
        raise CodexAuthError('Codex token is malformed') from None
