import pytest
from pydantic import ValidationError

from ovid_core import MessageCodec, PersistenceError


def test_message_codec_rejects_invalid_payloads_safely() -> None:
    codec = MessageCodec()
    for payload in (b'{"content":"secret-value"}', b'not-json'):
        with pytest.raises(PersistenceError, match='invalid') as error:
            codec.decode(payload)

        assert isinstance(error.value.__cause__, ValidationError)
        assert 'secret-value' not in str(error.value)
