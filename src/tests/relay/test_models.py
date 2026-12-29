from datetime import datetime

import pytest
from pydantic import ValidationError

from ovid_core.relay.models import RelayAddress, RelayIdentity, RelayMessage, RelayMessageId


def test_relay_values_reject_invalid_addresses_times_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        RelayAddress('')
    with pytest.raises(ValidationError, match='timezone'):
        RelayMessage(
            id=RelayMessageId.new(),
            sender=RelayAddress('sender'),
            recipient=RelayAddress('recipient'),
            content='message',
            sent_at=datetime.now(),
        )
    with pytest.raises(ValidationError, match='Extra inputs'):
        RelayIdentity.model_validate({'address': 'sender', 'display_name': 'Sender', 'status': 'running'})
