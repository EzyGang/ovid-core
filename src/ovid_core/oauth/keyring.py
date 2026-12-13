import asyncio
import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import keyring
from filelock import FileLock, Timeout
from keyring.errors import KeyringError
from pydantic import Field, JsonValue, SecretStr, TypeAdapter, ValidationError

from ovid_core.models import BaseModel
from ovid_core.oauth.errors import OAuthErrors
from ovid_core.oauth.store import TokenSnapshot


class _StoredSnapshot(BaseModel):
    revision: int = Field(ge=0)
    tokens: dict[str, JsonValue] | None = Field(repr=False)


_RECORD_ADAPTER = TypeAdapter(dict[str, JsonValue])


class KeyringTokenStore[Tokens: BaseModel]:
    """Store tokens with a revision in one system keyring record under a process-shared file lock.

    A record without a `revision` key is a flat token record with revision zero.
    """

    def __init__(self, *, token_type: type[Tokens], service: str, account: str, errors: OAuthErrors) -> None:
        self._token_type = token_type
        self._service = service
        self._account = account
        self._errors = errors
        identity = f'{len(service)}:{service}{account}'.encode()
        self._lock_name = f'{hashlib.sha256(identity).hexdigest()}.lock'

    async def load(self) -> Tokens | None:
        return (await self.load_snapshot()).tokens

    async def load_snapshot(self) -> TokenSnapshot[Tokens]:
        return await asyncio.to_thread(self._read_snapshot)

    async def save(self, tokens: Tokens) -> None:
        await self._mutate(tokens)

    async def delete(self) -> None:
        await self._mutate(None)

    async def compare_and_swap(self, expected_revision: int, tokens: Tokens) -> bool:
        return await self._mutate(tokens, expected_revision)

    async def _mutate(self, tokens: Tokens | None, expected_revision: int | None = None) -> bool:
        task = asyncio.create_task(asyncio.to_thread(self._replace, tokens, expected_revision))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    @contextmanager
    def _hold_lock(self) -> Generator[None]:
        try:
            directory = Path.home() / '.ovid-core-keyring'
            directory.mkdir(mode=0o700, exist_ok=True)
            with FileLock(directory / self._lock_name, timeout=5, mode=0o600):
                yield
        except KeyringError, ValidationError, ValueError, OSError, Timeout:
            raise self._errors('credentials could not be accessed in the system keyring') from None

    def _read(self) -> _StoredSnapshot:
        serialized = keyring.get_password(self._service, self._account)
        if serialized is None:
            return _StoredSnapshot(revision=0, tokens=None)
        record = _RECORD_ADAPTER.validate_json(serialized)
        if 'revision' not in record:
            return _StoredSnapshot(revision=0, tokens=record)
        return _StoredSnapshot.model_validate(record)

    def _read_snapshot(self) -> TokenSnapshot[Tokens]:
        with self._hold_lock():
            record = self._read()
            tokens = None if record.tokens is None else self._token_type.model_validate(record.tokens)
            return TokenSnapshot[Tokens](revision=record.revision, tokens=tokens)

    def _replace(self, tokens: Tokens | None, expected_revision: int | None = None) -> bool:
        with self._hold_lock():
            current = self._read()
            if expected_revision is not None and current.revision != expected_revision:
                return False
            payload = None if tokens is None else _clear_record(tokens)
            serialized = _StoredSnapshot(revision=current.revision + 1, tokens=payload).model_dump_json()
            keyring.set_password(self._service, self._account, serialized)
            return True


def _clear_record(tokens: BaseModel) -> dict[str, JsonValue]:
    record = tokens.model_dump(mode='json')
    for name, value in tokens:
        if isinstance(value, SecretStr):
            record[name] = value.get_secret_value()

    return record
