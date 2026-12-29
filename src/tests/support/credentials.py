from collections.abc import Awaitable, Callable

from ovid_core.routing import ModelProviderOption, SelectionOption


class MemoryStore[Credential]:
    def __init__(self) -> None:
        self.value: Credential | None = None

    async def load(self) -> Credential | None:
        return self.value

    async def save(self, credential: Credential, /) -> None:
        self.value = credential

    async def delete(self) -> None:
        self.value = None


def build_provider_option(provider: str) -> ModelProviderOption:
    return ModelProviderOption(
        value=provider,
        label=provider,
        models=(SelectionOption(value='model', label='model'),),
    )


def build_provider_loader(option: ModelProviderOption) -> Callable[[], Awaitable[ModelProviderOption]]:
    async def load() -> ModelProviderOption:
        return option

    return load
