import asyncio
import os
import stat
from pathlib import Path
from typing import ClassVar
from unittest import SkipTest

from ovid_core.artifacts.models import ArtifactStore, get_artifact_id
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.testing.stores._suite import StoreSuite, expect


class ArtifactStoreSuite(StoreSuite[ArtifactStore]):
    """The contract of an `ArtifactStore`."""

    has_posix_modes: ClassVar[bool] = os.name == 'posix'

    async def test_a_written_artifact_belongs_to_one_conversation(self) -> None:
        async with self._use_store() as store:
            owner, other = ConversationId.new(), ConversationId.new()

            artifact = await store.write_artifact(owner, 'full output ✓\n')

            text = await asyncio.to_thread(artifact.path.read_bytes)
            expect(text, 'full output ✓\n'.encode(), 'The file holds the complete text as UTF-8.')
            expect(get_artifact_id(artifact.address), artifact.id, 'The address names the ID of the artifact.')
            expect(await store.find_artifact(owner, artifact.id), artifact, 'The conversation finds its artifact.')
            expect(await store.find_artifact(other, artifact.id), None, 'Another conversation does not find it.')

    async def test_a_reserved_artifact_is_found_when_its_file_exists(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()
            reserved, other = [await store.create_artifact(conversation_id) for _ in range(2)]

            expect(reserved.id != other.id, True, 'Each reservation has a new ID.')
            expect(await asyncio.to_thread(reserved.path.exists), False, 'A reservation creates no file.')
            expect(await store.find_artifact(conversation_id, reserved.id), None, 'An artifact needs its file.')
            await asyncio.to_thread(reserved.path.write_text, 'later')
            expect(await store.find_artifact(conversation_id, reserved.id), reserved, 'The file completes it.')

    async def test_an_unknown_or_bad_id_finds_nothing(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()
            artifact = await store.write_artifact(conversation_id, 'text')

            for bad in ('', '0123456789abcdef', artifact.id.upper() + 'A', artifact.id[:-1], f'../{artifact.id}'):
                expect(await store.find_artifact(conversation_id, bad), None, f'The ID {bad!r} finds nothing.')

    async def test_only_the_user_can_read_an_artifact(self) -> None:
        if not self.has_posix_modes:
            raise SkipTest('This system has no POSIX file modes, so the case cannot check who can read an artifact')
        async with self._use_store() as store:
            artifact = await store.write_artifact(ConversationId.new(), 'text')

            expect(await _get_mode(artifact.path), 0o600, 'Only the user can read the file.')
            expect(await _get_mode(artifact.path.parent), 0o700, 'Only the user can read the folder.')

    async def test_an_artifact_survives_a_restart(self) -> None:
        self._require_durable()
        conversation_id = ConversationId.new()
        async with self._use_store() as store:
            artifact = await store.write_artifact(conversation_id, 'text')

        async with self._use_store() as store:
            found = await store.find_artifact(conversation_id, artifact.id)
            expect(found, artifact, 'The artifact is durable when write_artifact returns.')


async def _get_mode(path: Path) -> int:
    return stat.S_IMODE((await asyncio.to_thread(path.stat)).st_mode)
