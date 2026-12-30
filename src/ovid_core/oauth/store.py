from abc import abstractmethod
from typing import Protocol, runtime_checkable

from pydantic import Field

from ovid_core.models import BaseModel


class TokenSnapshot[Tokens: BaseModel](BaseModel):
    revision: int = Field(ge=0)
    tokens: Tokens | None = Field(repr=False)


class TokenStore[Tokens: BaseModel](Protocol):
    @abstractmethod
    async def load(self) -> Tokens | None: ...

    @abstractmethod
    async def save(self, tokens: Tokens) -> None: ...

    @abstractmethod
    async def delete(self) -> None: ...

    @abstractmethod
    async def load_snapshot(self) -> TokenSnapshot[Tokens]: ...

    @abstractmethod
    async def compare_and_swap(self, expected_revision: int, tokens: Tokens) -> bool: ...


@runtime_checkable
class ConditionalDeleteTokenStore[Tokens: BaseModel](TokenStore[Tokens], Protocol):
    """A store that can delete one revision. Without it, a login that the provider ended stays in the store."""

    @abstractmethod
    async def compare_and_delete(self, expected_revision: int) -> bool: ...


class MemoryTokenStore[Tokens: BaseModel]:
    def __init__(self) -> None:
        self._tokens: Tokens | None = None
        self._revision = 0

    async def load(self) -> Tokens | None:
        return self._tokens

    async def save(self, tokens: Tokens) -> None:
        self._tokens = tokens
        self._revision += 1

    async def delete(self) -> None:
        self._tokens = None
        self._revision += 1

    async def load_snapshot(self) -> TokenSnapshot[Tokens]:
        return TokenSnapshot[Tokens](revision=self._revision, tokens=self._tokens)

    async def compare_and_swap(self, expected_revision: int, tokens: Tokens) -> bool:
        if self._revision != expected_revision:
            return False
        self._tokens = tokens
        self._revision += 1
        return True

    async def compare_and_delete(self, expected_revision: int) -> bool:
        if self._revision != expected_revision:
            return False
        await self.delete()
        return True
