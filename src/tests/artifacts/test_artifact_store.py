import os
import stat
import time
from datetime import timedelta
from pathlib import Path
from typing import TextIO

import pytest
from pytest_mock import MockerFixture

from ovid_core.artifacts import FileArtifactStore, get_artifact_id
from ovid_core.runtime import ConversationId


async def test_an_artifact_is_private_to_its_owner_and_to_its_conversation(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path / 'artifacts', keep_for=timedelta(days=7))
    owner, other = ConversationId.new(), ConversationId.new()

    artifact = await store.write_artifact(owner, 'full output\n')
    reserved = await store.create_artifact(owner)

    assert artifact.address == f'artifact://{artifact.id}'
    assert artifact.path.read_text() == 'full output\n'
    assert reserved.path.parent == artifact.path.parent
    assert reserved.id != artifact.id
    assert not reserved.path.exists()
    assert await store.find_artifact(owner, artifact.id) == artifact
    assert await store.find_artifact(owner, reserved.id) is None
    assert await store.find_artifact(other, artifact.id) is None


@pytest.mark.skipif(os.name != 'posix', reason='Windows has no POSIX file modes')
async def test_an_artifact_and_its_folder_are_readable_only_by_the_user(tmp_path: Path) -> None:
    store = FileArtifactStore(tmp_path / 'artifacts', keep_for=timedelta(days=7))

    artifact = await store.write_artifact(ConversationId.new(), 'full output\n')

    assert stat.S_IMODE(artifact.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(artifact.path.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize('artifact_id', ['', '0123456789ABCDEF', '0123456789abcde', '../0123456789abcdef'])
async def test_find_rejects_a_malformed_id(tmp_path: Path, artifact_id: str) -> None:
    store = FileArtifactStore(tmp_path, keep_for=timedelta(days=7))

    assert await store.find_artifact(ConversationId.new(), artifact_id) is None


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

    def open_full_disk(descriptor: int, mode: str, *, encoding: str, errors: str) -> TextIO:
        target = open_descriptor(descriptor, mode, encoding=encoding, errors=errors)
        mocker.patch.object(target, 'write', side_effect=OSError('disk full'))
        return target

    mocker.patch('ovid_core.artifacts.store.os.fdopen', side_effect=open_full_disk)

    with pytest.raises(OSError, match='disk full'):
        await store.write_artifact(ConversationId.new(), 'text')

    assert list(tmp_path.glob('*/*')) == []
