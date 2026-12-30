import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass

from ovid_core.authentication.contracts import (
    AuthenticationFlow,
    AuthenticationFlowSession,
    ProviderCredentialBinding,
    ProviderModelLoader,
)
from ovid_core.authentication.models import (
    AuthenticationFlowDescriptor,
    AuthenticationState,
    AuthenticationStatus,
    ProviderAuthentication,
)
from ovid_core.errors import (
    AuthenticationError,
    CredentialError,
    ErrorCode,
    ModelResolutionError,
    ProviderLoginError,
    ProviderPackageError,
)
from ovid_core.routing import ModelProviderOption, ModelSelectionOptions, build_model_selection_options_from_providers


@dataclass(frozen=True, slots=True)
class ProviderDefinition:
    id: str
    label: str
    flows: tuple[AuthenticationFlow, ...]
    credentials: ProviderCredentialBinding
    load_models: ProviderModelLoader
    is_login_rejected: Callable[[], Awaitable[bool]] | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.label:
            raise ValueError('provider id and label must not be empty')
        flow_ids = tuple(flow.id for flow in self.flows)
        if not flow_ids or len(set(flow_ids)) != len(flow_ids):
            raise ValueError(f'provider {self.id!r} must have unique authentication flows')

    async def is_connected(self) -> bool:
        return await self.credentials.is_connected()

    async def get_state(self) -> AuthenticationState:
        if not await self.is_connected():
            return 'disconnected'
        if self.is_login_rejected is not None and await self.is_login_rejected():
            return 'rejected'
        return 'connected'

    async def disconnect(self) -> None:
        await self.credentials.disconnect()

    async def create_session(self, flow_id: str) -> AuthenticationFlowSession:
        flow = next((candidate for candidate in self.flows if candidate.id == flow_id), None)
        if flow is None:
            raise AuthenticationError(f'Authentication flow {flow_id!r} is not available for provider {self.id!r}')
        return await flow.create_session()

    async def fetch_models(self) -> ModelProviderOption:
        options = await self.load_models()
        if options.value != self.id:
            raise ModelResolutionError(f'Model options for provider {self.id!r} returned a different provider')
        return options


class ProviderRegistry:
    def __init__(self, definitions: Sequence[ProviderDefinition]) -> None:
        mapped = {definition.id: definition for definition in definitions}
        if not mapped:
            raise ValueError('at least one provider definition is required')
        if len(mapped) != len(definitions):
            raise ValueError('provider definition ids must be unique')
        self._definitions = tuple(definitions)
        self._by_id = mapped

    @property
    def definitions(self) -> tuple[ProviderDefinition, ...]:
        return self._definitions

    def get_provider(self, provider_id: str) -> ProviderDefinition:
        try:
            return self._by_id[provider_id]
        except KeyError:
            raise AuthenticationError(f'Provider {provider_id!r} is not available') from None

    async def get_status(
        self,
        active: Mapping[str, AuthenticationState] | None = None,
    ) -> AuthenticationStatus:
        states = await asyncio.gather(*(definition.get_state() for definition in self._definitions))
        active_states = active or {}
        providers = []
        for definition, default_state in zip(self._definitions, states, strict=True):
            state = active_states.get(definition.id, default_state)
            providers.append(
                ProviderAuthentication(
                    id=definition.id,
                    label=definition.label,
                    state=state,
                    flows=tuple(
                        AuthenticationFlowDescriptor(id=flow.id, label=flow.label) for flow in definition.flows
                    ),
                )
            )
        return AuthenticationStatus(
            configured=any(provider.state in {'connected', 'rejected'} for provider in providers),
            providers=tuple(providers),
        )

    async def get_model_options(self) -> ModelSelectionOptions:
        connected = await asyncio.gather(*(definition.is_connected() for definition in self._definitions))
        definitions = tuple(
            definition for definition, is_connected in zip(self._definitions, connected, strict=True) if is_connected
        )
        if not definitions:
            raise AuthenticationError('No model provider is connected')

        # With `return_exceptions`, gather waits for every load, so a failed call leaves no load in the background.
        results = await asyncio.gather(
            *(definition.fetch_models() for definition in definitions),
            return_exceptions=True,
        )
        providers: list[ModelProviderOption] = []
        rejections: dict[str, CredentialError] = {}
        for definition, result in zip(definitions, results, strict=True):
            if (
                isinstance(result, CredentialError | ModelResolutionError)
                and result.code is ErrorCode.PROVIDER_UNAVAILABLE
            ):
                outage = ProviderLoginError(
                    f'{definition.label} cannot be reached. Check the network connection and try again.'
                )
                outage.code = ErrorCode.PROVIDER_UNAVAILABLE
                raise outage from result
            if isinstance(result, CredentialError):
                rejections[definition.id] = result
            elif isinstance(result, ModelProviderOption):
                providers.append(result)
            elif not isinstance(result, ProviderPackageError):
                raise result
        if not providers and not rejections:
            raise next(result for result in results if isinstance(result, ProviderPackageError))
        if not providers:
            *others, last = (definition.label for definition in definitions if definition.id in rejections)
            labels = f'{", ".join(others)} and {last}' if others else last
            raise ProviderLoginError(f'{labels} rejected the saved login') from next(iter(rejections.values()))

        return build_model_selection_options_from_providers(providers, rejected=tuple(rejections))
