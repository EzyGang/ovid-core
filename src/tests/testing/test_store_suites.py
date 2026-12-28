import asyncio
import os
from collections.abc import Sequence
from datetime import timedelta
from functools import cached_property
from pathlib import Path
from unittest import SkipTest

import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from ovid_core import InMemoryConversationStore
from ovid_core.artifacts import FileArtifactStore
from ovid_core.codex import CodexTokens, KeyringCodexTokenStore, MemoryCodexTokenStore
from ovid_core.compaction import InMemoryPrunedResultStore
from ovid_core.conversation_state import InMemoryConversationStateStore
from ovid_core.journal import JournalEntry
from ovid_core.messages import AgentMessage
from ovid_core.persistence import ConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.testing import (
    ArtifactStoreSuite,
    ConversationStateStoreSuite,
    ConversationStoreSuite,
    PrunedResultStoreSuite,
    TokenStoreSuite,
)
from tests.support.partial_consumer import AppendOnlyStore


class TestInMemoryConversationStore(ConversationStoreSuite):
    durable = False

    async def open_store(self) -> InMemoryConversationStore:
        return InMemoryConversationStore()


class TestInMemoryConversationStateStore(ConversationStateStoreSuite):
    durable = False

    async def open_store(self) -> InMemoryConversationStateStore:
        return InMemoryConversationStateStore()


class TestSharedConversationStateStore(ConversationStateStoreSuite):
    @cached_property
    def store(self) -> InMemoryConversationStateStore:
        return InMemoryConversationStateStore()

    async def open_store(self) -> InMemoryConversationStateStore:
        return self.store


class TestInMemoryPrunedResultStore(PrunedResultStoreSuite):
    durable = False

    async def open_store(self) -> InMemoryPrunedResultStore:
        return InMemoryPrunedResultStore()


class TestSharedPrunedResultStore(PrunedResultStoreSuite):
    @cached_property
    def store(self) -> InMemoryPrunedResultStore:
        return InMemoryPrunedResultStore()

    async def open_store(self) -> InMemoryPrunedResultStore:
        return self.store


class TestFileArtifactStore(ArtifactStoreSuite):
    @pytest.fixture(autouse=True)
    def set_root(self, tmp_path: Path) -> None:
        self.root = tmp_path / 'artifacts'

    async def open_store(self) -> FileArtifactStore:
        return FileArtifactStore(self.root, keep_for=timedelta(days=7))


class CodexTokenSuite(TokenStoreSuite[CodexTokens]):
    def build_tokens(self, label: str) -> CodexTokens:
        return CodexTokens(
            id_token=SecretStr(f'id-{label}'),
            access_token=SecretStr(f'access-{label}'),
            refresh_token=SecretStr(f'refresh-{label}'),
        )


class TestMemoryTokenStore(CodexTokenSuite):
    durable = False

    async def open_store(self) -> MemoryCodexTokenStore:
        return MemoryCodexTokenStore()


class TestKeyringTokenStore(CodexTokenSuite):
    @pytest.fixture(autouse=True)
    def replace_keyring(self, mocker: MockerFixture, tmp_path: Path) -> None:
        values: dict[tuple[str, str], str] = {}
        mocker.patch('ovid_core.oauth.keyring.Path.home', return_value=tmp_path)
        mocker.patch('keyring.get_password', side_effect=lambda service, account: values.get((service, account)))
        mocker.patch(
            'keyring.set_password',
            side_effect=lambda service, account, value: values.__setitem__((service, account), value),
        )

    async def open_store(self) -> KeyringCodexTokenStore:
        return KeyringCodexTokenStore(service='test', account='user')


class SplitAppendStore(InMemoryConversationStore):
    async def append_entries(self, conversation_id: ConversationId, entries: Sequence[JournalEntry]) -> None:
        for entry in entries:
            await super().append_entries(conversation_id, (entry,))
            await asyncio.sleep(0)


class IgnoredHistoryStore(InMemoryConversationStore):
    async def commit(
        self,
        conversation_id: ConversationId,
        messages: tuple[AgentMessage, ...],
        history: tuple[AgentMessage, ...],
    ) -> None:
        await self.append(conversation_id, messages)


class GivenStoreSuite(ConversationStoreSuite):
    def __init__(self, store: ConversationStore) -> None:
        self.store = store
        self.closed = 0

    async def open_store(self) -> ConversationStore:
        return self.store

    async def close_store(self, store: ConversationStore) -> None:
        assert store is self.store
        self.closed += 1


async def test_a_store_that_breaks_a_rule_fails_with_the_rule_and_both_values() -> None:
    split, ignored = GivenStoreSuite(SplitAppendStore()), GivenStoreSuite(IgnoredHistoryStore())

    for case in (
        split.test_the_entries_of_one_append_appear_together,
        split.test_a_cancelled_append_stores_all_entries_or_none,
    ):
        with pytest.raises(AssertionError, match='append_entries stores all entries of a call or none'):
            await case()
    with pytest.raises(AssertionError, match=r'(?s)load returns the history.*Expected: .*summary.*Actual: .*two'):
        await ignored.test_commit_replaces_the_history_when_it_differs()
    assert (split.closed, ignored.closed) == (2, 1)


async def test_a_case_without_its_protocol_or_its_crash_is_skipped_with_the_reason() -> None:
    plain, shared = GivenStoreSuite(AppendOnlyStore()), GivenStoreSuite(InMemoryConversationStore())

    with pytest.raises(SkipTest, match='AppendOnlyStore does not implement DeferredToolRequestStore: a run that waits'):
        await plain.test_deferred_requests_stay_until_they_are_cleared()
    with pytest.raises(SkipTest, match='GivenStoreSuite does not override crash_store'):
        await shared.test_a_crash_between_two_steps_keeps_the_open_run_for_the_recovery()
    assert (plain.closed, shared.closed) == (1, 1)


async def test_a_system_without_posix_modes_skips_the_mode_case(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(ArtifactStoreSuite, 'has_posix_modes', False)
    suite = TestFileArtifactStore()
    suite.root = tmp_path

    with pytest.raises(SkipTest, match='no POSIX file modes'):
        await suite.test_only_the_user_can_read_an_artifact()


async def test_a_store_with_files_for_other_users_fails(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(ArtifactStoreSuite, 'has_posix_modes', True)
    open_file = os.open
    mocker.patch('ovid_core.artifacts.store.os.open', side_effect=lambda path, flags, _: open_file(path, flags, 0o644))
    suite = TestFileArtifactStore()
    suite.root = tmp_path

    with pytest.raises(AssertionError, match='Only the user can read the file'):
        await suite.test_only_the_user_can_read_an_artifact()
