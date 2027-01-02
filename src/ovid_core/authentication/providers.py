from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import httpx2
from pydantic import SecretStr

from ovid_core.adapters.pydantic_ai import ClaudeSubscriptionModelFactory, CodexSubscriptionModelFactory
from ovid_core.adapters.pydantic_ai.models import get_api_key_provider_options, get_available_api_key_providers
from ovid_core.authentication.api_key import APIKeyAuthenticationFlow
from ovid_core.authentication.bindings import StoredAPIKeyBinding
from ovid_core.authentication.claude import (
    ClaudeCredentialBinding,
    create_claude_browser_authentication_flow,
    create_claude_code_authentication_flow,
)
from ovid_core.authentication.codex import (
    CodexBrowserAuthenticationFlow,
    CodexCredentialBinding,
    CodexDeviceAuthenticationFlow,
)
from ovid_core.authentication.contracts import APIKeyCredentialBinding, CredentialStore
from ovid_core.authentication.registry import ProviderDefinition, ProviderRegistry
from ovid_core.claude import ClaudeAuth, ClaudeTokens
from ovid_core.codex import CodexAuth, CodexTokens
from ovid_core.routing import ModelProviderOption


_CODEX_PROVIDER = 'codex-subscription'
_CLAUDE_PROVIDER = 'claude-subscription'

type APIKeyStoreFactory = Callable[[str], CredentialStore[SecretStr]]


@dataclass(frozen=True, slots=True)
class ClaudeProviderParts:
    auth: ClaudeAuth
    store: CredentialStore[ClaudeTokens]
    model_factory: ClaudeSubscriptionModelFactory


def create_default_provider_registry(
    *,
    api_key_store: APIKeyStoreFactory,
    codex_auth: CodexAuth,
    codex_store: CredentialStore[CodexTokens],
    http_client: httpx2.AsyncClient,
    model_factory: CodexSubscriptionModelFactory,
    excluded_provider_ids: Collection[str] = frozenset(),
    custom_definitions: Sequence[ProviderDefinition] = (),
    claude: ClaudeProviderParts | None = None,
) -> ProviderRegistry:
    excluded = frozenset(excluded_provider_ids)
    defaults: list[ProviderDefinition] = []
    if _CODEX_PROVIDER not in excluded:
        codex_definition = create_codex_subscription_provider_definition(
            auth=codex_auth,
            store=codex_store,
            http_client=http_client,
            model_factory=model_factory,
        )
        defaults.append(codex_definition)
    if claude is not None and _CLAUDE_PROVIDER not in excluded:
        claude_definition = create_claude_subscription_provider_definition(
            auth=claude.auth,
            store=claude.store,
            http_client=http_client,
            model_factory=claude.model_factory,
        )
        defaults.append(claude_definition)
    defaults.extend(
        _create_catalog_provider_definition(provider, StoredAPIKeyBinding(api_key_store(provider)))
        for provider in get_available_api_key_providers()
        if provider not in excluded
    )
    definitions = _merge_definitions(
        defaults=defaults,
        custom=custom_definitions,
        excluded=excluded,
    )
    return ProviderRegistry(definitions)


def create_api_key_provider_definition(
    *,
    options: ModelProviderOption,
    binding: APIKeyCredentialBinding,
) -> ProviderDefinition:
    async def load_models() -> ModelProviderOption:
        return options

    return ProviderDefinition(
        id=options.value,
        label=options.label,
        flows=(APIKeyAuthenticationFlow(binding=binding),),
        credentials=binding,
        load_models=load_models,
    )


def _create_catalog_provider_definition(provider: str, binding: APIKeyCredentialBinding) -> ProviderDefinition:
    async def load_models() -> ModelProviderOption:
        """Read the catalog for each call, because a price update adds models while the application runs."""
        return get_api_key_provider_options(provider)

    return ProviderDefinition(
        id=provider,
        label=provider,
        flows=(APIKeyAuthenticationFlow(binding=binding),),
        credentials=binding,
        load_models=load_models,
    )


def create_codex_subscription_provider_definition(
    *,
    auth: CodexAuth,
    store: CredentialStore[CodexTokens],
    http_client: httpx2.AsyncClient,
    model_factory: CodexSubscriptionModelFactory,
) -> ProviderDefinition:
    binding = CodexCredentialBinding(auth=auth, store=store)
    return ProviderDefinition(
        id=_CODEX_PROVIDER,
        label='Codex subscription',
        flows=(
            CodexBrowserAuthenticationFlow(auth=auth, http_client=http_client),
            CodexDeviceAuthenticationFlow(auth=auth),
        ),
        credentials=binding,
        load_models=model_factory.load_provider_options,
        is_login_rejected=auth.is_login_rejected,
    )


def create_claude_subscription_provider_definition(
    *,
    auth: ClaudeAuth,
    store: CredentialStore[ClaudeTokens],
    http_client: httpx2.AsyncClient,
    model_factory: ClaudeSubscriptionModelFactory,
) -> ProviderDefinition:
    return ProviderDefinition(
        id=_CLAUDE_PROVIDER,
        label='Claude subscription',
        flows=(
            create_claude_browser_authentication_flow(auth=auth, http_client=http_client),
            create_claude_code_authentication_flow(auth=auth),
        ),
        credentials=ClaudeCredentialBinding(auth=auth, store=store),
        load_models=model_factory.load_provider_options,
        is_login_rejected=auth.is_login_rejected,
    )


def _merge_definitions(
    *,
    defaults: Sequence[ProviderDefinition],
    custom: Sequence[ProviderDefinition],
    excluded: frozenset[str],
) -> tuple[ProviderDefinition, ...]:
    custom_by_id = {definition.id: definition for definition in custom}
    if len(custom_by_id) != len(custom):
        raise ValueError('custom provider definition ids must be unique')

    merged = [custom_by_id.pop(definition.id, definition) for definition in defaults]
    merged.extend(definition for definition in custom if definition.id in custom_by_id)
    return tuple(definition for definition in merged if definition.id not in excluded)
