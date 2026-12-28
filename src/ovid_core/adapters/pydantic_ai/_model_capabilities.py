from pydantic_ai.models import Model
from pydantic_ai.native_tools import WebFetchTool, WebSearchTool

from ovid_core.routing.models import ModelCapabilities, NativeCompactionSupport, PromptCacheSupport


def get_model_capabilities(runtime: Model, *, image_input: bool | None) -> ModelCapabilities:
    """Read the facts of a model that no other model wraps, because a wrapper hides its class."""
    profile = runtime.profile
    native_tools = profile.get('supported_native_tools', frozenset())

    return ModelCapabilities(
        tools=bool(profile.get('supports_tools', True)),
        json_schema_output=bool(profile.get('supports_json_schema_output', False)),
        json_object_output=bool(profile.get('supports_json_object_output', False)),
        image_output=bool(profile.get('supports_image_output', False)),
        thinking=bool(profile.get('supports_thinking', False)),
        input_token_counting=type(runtime).count_tokens is not Model.count_tokens,
        native_web_search=WebSearchTool in native_tools,
        native_web_fetch=WebFetchTool in native_tools,
        image_input=bool(profile.get('supports_image_input', True)) if image_input is None else image_input,
        prompt_cache=_get_prompt_cache_support(runtime),
        native_compaction=_get_native_compaction_support(runtime),
    )


def _get_prompt_cache_support(runtime: Model) -> PromptCacheSupport | None:
    if _is_openai_responses(runtime):
        return 'openai'
    if _has_class(runtime, 'AnthropicModel'):
        return 'anthropic'

    profile = dict(runtime.profile)
    # Only the Claude models of these two routes take a cache mark on the tools and a lifetime.
    if _has_class(runtime, 'BedrockConverseModel') and profile.get('bedrock_supports_tool_caching'):
        return 'bedrock'
    if _has_class(runtime, 'OpenRouterModel') and profile.get('openrouter_supports_tool_cache'):
        return 'openrouter'

    return None


def _get_native_compaction_support(runtime: Model) -> NativeCompactionSupport | None:
    if _is_openai_responses(runtime):
        # OpenAI keeps no response of a model without storage, so that model must compact through its own request.
        return 'openai_stateless' if dict(runtime.settings or {}).get('openai_store') is False else 'openai'

    return 'anthropic' if _has_class(runtime, 'AnthropicModel') else None


def _is_openai_responses(runtime: Model) -> bool:
    """Other vendors use the same class for their own endpoints, which can refuse the settings of OpenAI."""
    return runtime.system == 'openai' and _has_class(runtime, 'OpenAIResponsesModel')


def _has_class(runtime: Model, name: str) -> bool:
    """Compare the name, because an import of the class loads the SDK of a provider that the application may not use."""
    return any(base.__name__ == name for base in type(runtime).__mro__)
