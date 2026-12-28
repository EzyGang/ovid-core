from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import ClassVar
from unittest import SkipTest

from ovid_core.persistence import ConversationStore


class StoreSuite[Store](ABC):
    """The cases of one store contract, as async `test_*` methods without a dependency on a test runner.

    A runner makes one instance for each case. pytest and `unittest` report a `SkipTest` of a case as skipped.
    """

    durable: ClassVar[bool] = True
    """Set this to `False` for a store that loses its data when it closes. The suite then skips the restart cases."""

    @abstractmethod
    async def open_store(self) -> Store:
        """Open the store. Each call in one case opens the same data, and each case starts without data."""

    async def close_store(self, store: Store) -> None:
        """Release what `open_store` took. The default does nothing."""
        del store

    @asynccontextmanager
    async def _use_store(self) -> AsyncGenerator[Store]:
        store = await self.open_store()
        try:
            yield store
        finally:
            await self.close_store(store)

    def _require_durable(self) -> None:
        if not self.durable:
            raise SkipTest(f'{type(self).__name__} sets durable = False: the store loses its data when it closes')


def require_protocol[Protocol](store: ConversationStore, protocol: type[Protocol], *, missing: str) -> Protocol:
    if isinstance(store, protocol):
        return store

    raise SkipTest(f'{type(store).__name__} does not implement {protocol.__name__}: {missing}')


def expect[Value](actual: Value, expected: Value, rule: str) -> None:
    if actual != expected:
        raise AssertionError(f'{rule}\nExpected: {expected!r}\nActual: {actual!r}')


@contextmanager
def expect_error(error: type[Exception], rule: str) -> Generator[None]:
    try:
        yield
    except error:
        return

    raise AssertionError(f'{rule}\nExpected: {error.__name__}\nActual: no error')
