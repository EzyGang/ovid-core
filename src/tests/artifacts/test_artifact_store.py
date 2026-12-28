import os
import time
from datetime import timedelta
from pathlib import Path
from typing import TextIO

import pytest
from pytest_mock import MockerFixture

from ovid_core.artifacts import FileArtifactStore, get_artifact_id
from ovid_core.runtime import ConversationId


@pytest.mark.parametrize(
    ('address', 'expected'),
    [
        ('artifact://0123456789abcdef', '0123456789abcdef'),
        ('artifact://0123456789abcdef:1-5', None),
        ('pruned://0123456789abcdef', None),
        ('artifact://0123456789ABCDEF', None),
    ],
)
def test_get_artifact_id_accepts_only_a_complete_address(address: str, expected: str | None) -> None:
    assert get_artifact_id(address) == expected


async def test_the_store_removes_expired_artifacts_at_most_once_an_hour(tmp_path: Path) -> None:
    conversation_id = ConversationId.new()
    first = FileArtifactStore(tmp_path, keep_for=timedelta(days=7))
    expired = await first.write_artifact(conversation_id, 'old')
    fresh = await first.write_artifact(conversation_id, 'fresh')
    aged = time.time() - timedelta(days=8).total_seconds()
    os.utime(expired.path, (aged, aged))

    second = FileArtifactStore(tmp_path, keep_for=timedelta(days=7))
    kept = await second.write_artifact(conversation_id, 'new')
    os.utime(kept.path, (aged, aged))
    await second.write_artifact(conversation_id, 'newer')

    assert not expired.path.exists()
    assert fresh.path.exists()
    assert kept.path.exists()


async def test_a_failed_write_leaves_no_partial_file(tmp_path: Path, mocker: MockerFixture) -> None:
    store = FileArtifactStore(tmp_path, keep_for=timedelta(days=7))
    open_descriptor = os.fdopen

    def open_full_disk(descriptor: int, mode: str, *, encoding: str, errors: str, newline: str) -> TextIO:
        target = open_descriptor(descriptor, mode, encoding=encoding, errors=errors, newline=newline)
        mocker.patch.object(target, 'write', side_effect=OSError('disk full'))
        return target

    mocker.patch('ovid_core.artifacts.store.os.fdopen', side_effect=open_full_disk)

    with pytest.raises(OSError, match='disk full'):
        await store.write_artifact(ConversationId.new(), 'text')

    assert list(tmp_path.glob('*/*')) == []
