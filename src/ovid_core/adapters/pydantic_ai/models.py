import logging
from collections.abc import Collection, Iterable
from functools import partial
from importlib.util import find_spec
from inspect import signature
from typing import Any, cast

from genai_prices import Usage as PriceUsage
from genai_prices import calc_price, wait_prices_updated_async
from pydantic import SecretStr
from pydantic_ai import ConcurrencyLimiter, UserError
from pydantic_ai.models import Model, infer_model, known_model_names
from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class
from pydantic_ai.providers.gateway import gateway_provider
from pydantic_ai.settings import ModelSettings, merge_model_settings

from ovid_core.adapters.pydantic_ai._model_capabilities import get_model_capabilities
from ovid_core.adapters.pydantic_ai._newer_models import find_newer_models
from ovid_core.config.models import ModelConfig
from ovid_core.credentials.resolvers import ProviderAPIKeyResolver
from ovid_core.errors import CredentialError, ModelResolutionError, ProviderPackageError
from ovid_core.routing.models import KnownModel, ModelHandle
from ovid_core.routing.options import ModelProviderOption, ModelSelectionOptions, build_model_selection_options


logger = logging.getLogger(__name__)

# The import of these SDKs takes seconds, so the list of providers only checks that they are installed.
_SLOW_PROVIDER_SDKS = {
    'anthropic': 'anthropic',
    'bedrock': 'boto3',
    'cohere': 'cohere',
    'google': 'google.genai',
    'google-cloud': 'google.genai',
    'google-interactions': 'google.genai',
    'groq': 'groq',
    'huggingface': 'huggingface_hub',
    'mistral': 'mistralai',
    'xai': 'xai_sdk',
}


class DefaultModelFactory:
    def __init__(self, *, provider_api_key: ProviderAPIKeyResolver | None = None) -> None:
        self._provider_api_key = provider_api_key

    async def build(self, *, model_id: str, config: ModelConfig) -> ModelHandle:
        resolver = self._provider_api_key
        try:
            limiter = (
                ConcurrencyLimiter(max_running=config.concurrency_limit)
                if config.concurrency_limit is not None
                else None
            )
            api_key = await resolver(model_id, config.provider) if resolver is not None else None
            runtime = _build_configured_model(api_key, config=config)
            context_window = await _find_context_window(runtime)
            capabilities = get_model_capabilities(runtime, image_input=config.image_input)
            if limiter is not None:
                runtime = ConcurrencyLimitedModel(runtime, limiter=limiter)

            handle = ModelHandle(
                model_id=model_id,
                model_name=runtime.model_name,
                capabilities=capabilities,
                runtime=runtime,
                context_window=context_window,
            )
            if resolver is not None:

                async def resolve() -> Model:
                    nonlocal api_key, runtime
                    try:
                        current_key = await resolver(model_id, config.provider)
                        if current_key != api_key:
                            replacement = _build_configured_model(current_key, config=config)
                            if limiter is not None:
                                replacement = ConcurrencyLimitedModel(replacement, limiter=limiter)
                            api_key, runtime = current_key, replacement
                        return runtime
                    except CredentialError:
                        raise
                    except Exception as error:
                        raise ModelResolutionError(_describe_build_failure(model_id, config, error)) from None

                handle.resolve = resolve
            return handle
        except CredentialError:
            raise
        except Exception as error:
            raise ModelResolutionError(_describe_build_failure(model_id, config, error)) from None


def _describe_build_failure(model_id: str, config: ModelConfig, error: Exception) -> str:
    """Show only the texts that Pydantic AI writes for its users. The text of another error can hold a key."""
    reason = type(error).__name__
    if isinstance(error, ImportError | UserError):
        reason = str(error)
    elif isinstance(error, ValueError) and not _is_known_provider(config.provider):
        reason = f'the provider {config.provider!r} is unknown'

    return f'model {model_id!r} construction failed: {reason}'


def _is_known_provider(provider: str) -> bool:
    try:
        infer_provider_class(provider)
    except ValueError:
        return False

    return True


def _build_configured_model(api_key: SecretStr | None, *, config: ModelConfig) -> Model:
    provider_factory = (
        _build_provider_from_environment if api_key is None else partial(_build_provider_with_api_key, api_key=api_key)
    )
    if config.provider == 'anthropic':
        # The Anthropic SDK is about one fifth of the import time, so only a Claude model loads it.
        from ovid_core.adapters.pydantic_ai._anthropic_fallback import FallbackBoundaryAnthropicModel

        runtime = FallbackBoundaryAnthropicModel(config.model, provider=provider_factory(config.provider))
    else:
        runtime = infer_model(_get_model_identifier(config), provider_factory=provider_factory)
    if config.settings:
        runtime._settings = merge_model_settings(runtime.settings, cast(ModelSettings, config.settings))
    return runtime


async def _resolve_model(handle: ModelHandle) -> Model:
    try:
        runtime = await handle.resolve() if handle.resolve is not None else handle.runtime
    except CredentialError, ModelResolutionError:
        raise
    except Exception:
        raise ModelResolutionError(f'model {handle.model_id!r} resolution failed') from None
    if not isinstance(runtime, Model):
        raise ModelResolutionError('Resolved model is not compatible with the Pydantic AI adapter')
    return runtime


def get_known_models() -> tuple[KnownModel, ...]:
    return tuple(_split_known_model(identifier) for identifier in known_model_names())


def get_available_api_key_models() -> tuple[KnownModel, ...]:
    available: list[KnownModel] = []
    for provider, known in _group_agent_models().items():
        available.extend(_find_api_key_models(provider=provider, known=known))
    return tuple(available)


def get_available_api_key_model_options() -> ModelSelectionOptions:
    return build_model_selection_options(models=get_available_api_key_models())


def get_available_api_key_providers() -> tuple[str, ...]:
    """Return the providers of `get_available_api_key_model_options` in the same order, but load no slow SDK.

    So a slow SDK that is installed but does not load stays in this list.
    """
    return tuple(
        sorted(provider for provider, known in _group_agent_models().items() if _is_available(provider, known))
    )


def get_api_key_provider_options(provider: str) -> ModelProviderOption:
    models = _find_api_key_models(provider=provider, known=_group_agent_models()[provider])
    if not models:
        raise ProviderPackageError(f'The package of the provider {provider!r} does not load')
    return build_model_selection_options(models=models).providers[0]


def _group_agent_models() -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for model in get_known_models():
        # A decision model answers typed questions and writes no text, but its profile does not tell this.
        if model.provider != 'test' and not model.provider.endswith('-decisions'):
            grouped.setdefault(model.provider, []).append(model.model)
    return grouped


def _is_available(provider: str, known: Collection[str]) -> bool:
    sdk = _SLOW_PROVIDER_SDKS.get(provider.removeprefix('gateway/'))
    return bool(_find_api_key_models(provider=provider, known=known)) if sdk is None else _is_installed(sdk)


def _is_installed(sdk: str) -> bool:
    try:
        return find_spec(sdk) is not None
    except ImportError:
        # The parent package of a nested module is not installed.
        return False


def _find_api_key_models(*, provider: str, known: Collection[str]) -> tuple[KnownModel, ...]:
    try:
        provider_class = infer_provider_class(provider)
    except Exception as error:
        # The import of a broken package can raise each type of error, and its text can hold a secret.
        sdk = _SLOW_PROVIDER_SDKS.get(provider.removeprefix('gateway/'))
        if not isinstance(error.__cause__, ModuleNotFoundError) or (sdk is not None and _is_installed(sdk)):
            logger.warning('The package of the provider %r does not load: %s', provider, type(error).__name__)
        return ()
    if 'api_key' not in signature(provider_class).parameters:
        return ()

    return tuple(
        KnownModel(provider=provider, model=name)
        for name in (*known, *find_newer_models(provider=provider, known=known))
        if (provider_class.model_profile(name) or {}).get('supports_tools', True)
    )


def get_available_model_options(*, additional_models: Iterable[KnownModel] = ()) -> ModelSelectionOptions:
    return build_model_selection_options(models=(*get_known_models(), *additional_models))


def _split_known_model(identifier: str) -> KnownModel:
    if identifier == 'test':
        return KnownModel(provider='test', model='test')
    provider, model = identifier.split(':', maxsplit=1)
    return KnownModel(provider=provider, model=model)


def _build_provider_from_environment(provider: str) -> Provider[Any]:
    try:
        return infer_provider(provider)
    except UserError as error:
        raise CredentialError(str(error)) from None


def _build_provider_with_api_key(provider: str, *, api_key: SecretStr) -> Provider[Any]:
    if provider.startswith('gateway/'):
        return gateway_provider(provider, api_key=api_key.get_secret_value())

    provider_class = infer_provider_class(provider)

    return cast(Any, provider_class)(api_key=api_key.get_secret_value())


def _get_model_identifier(config: ModelConfig) -> str:
    if config.provider == 'test' and config.model == 'test':
        return 'test'

    return f'{config.provider}:{config.model}'


async def _find_context_window(runtime: Model) -> int | None:
    """Look up the window again after the first price update, when the application runs `genai_prices.UpdatePrices`."""
    context_window = _get_context_window(runtime)
    if context_window is not None:
        return context_window

    try:
        updated = await wait_prices_updated_async(timeout=5)
    except Exception:
        # The updater raises the error of its last fetch, which can have any type.
        return None
    if not updated:
        return None

    # Some models read their profile in the constructor and then keep it without the window.
    vars(runtime).pop('profile', None)

    return _get_context_window(runtime)


def _get_context_window(runtime: Model) -> int | None:
    if runtime.base_url is not None:
        try:
            return calc_price(
                PriceUsage(),
                runtime.model_name,
                provider_api_url=runtime.base_url,
            ).model.context_window
        except LookupError:
            pass

    try:
        return calc_price(
            PriceUsage(),
            runtime.model_name,
            provider_id=runtime.system,
        ).model.context_window
    except LookupError:
        return None
