from collections.abc import Mapping
from types import MappingProxyType


_BEDROCK = ('AWS_BEARER_TOKEN_BEDROCK', 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN')
_CLOUDFLARE = ('CLOUDFLARE_API_TOKEN',)
_GATEWAY = ('PYDANTIC_AI_GATEWAY_API_KEY', 'PAIG_API_KEY')
_GOOGLE = ('GOOGLE_API_KEY', 'GEMINI_API_KEY')
_OPENAI = ('OPENAI_API_KEY',)

PROVIDER_SECRET_VARIABLES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        'alibaba': ('ALIBABA_API_KEY', 'DASHSCOPE_API_KEY'),
        'anthropic': ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN'),
        'azure': ('AZURE_OPENAI_API_KEY', 'AZURE_VOICELIVE_API_KEY'),
        'bedrock': _BEDROCK,
        'bedrock-mantle': _BEDROCK,
        'cerebras': ('CEREBRAS_API_KEY',),
        'cloudflare': _CLOUDFLARE,
        'cloudflare-decisions': _CLOUDFLARE,
        'cohere': ('CO_API_KEY',),
        'crusoe': ('CRUSOE_API_KEY',),
        'deepseek': ('DEEPSEEK_API_KEY',),
        'elevenlabs': ('ELEVENLABS_API_KEY',),
        'fireworks': ('FIREWORKS_API_KEY',),
        'gateway/anthropic': _GATEWAY,
        'gateway/bedrock': _GATEWAY,
        'gateway/google': _GATEWAY,
        'gateway/google-cloud': _GATEWAY,
        'gateway/groq': _GATEWAY,
        'gateway/openai': _GATEWAY,
        'github': ('GITHUB_API_KEY', 'GITHUB_TOKEN'),
        'github-copilot': ('GITHUB_COPILOT_API_KEY', 'GITHUB_COPILOT_API_TOKEN', 'COPILOT_GITHUB_TOKEN'),
        'google': _GOOGLE,
        'google-cloud': _GOOGLE,
        'google-decisions': _GOOGLE,
        'google-interactions': _GOOGLE,
        'groq': ('GROQ_API_KEY',),
        'heroku': ('HEROKU_INFERENCE_KEY',),
        'huggingface': ('HF_TOKEN',),
        'meta': ('META_API_KEY',),
        'mistral': ('MISTRAL_API_KEY',),
        'moonshotai': ('MOONSHOTAI_API_KEY',),
        'nebius': ('NEBIUS_API_KEY',),
        'ollama': ('OLLAMA_API_KEY',),
        'openai': _OPENAI,
        'openai-chat': _OPENAI,
        'openai-decisions': _OPENAI,
        'openrouter': ('OPENROUTER_API_KEY',),
        'otari': ('OTARI_API_KEY',),
        'ovhcloud': ('OVHCLOUD_API_KEY',),
        'sambanova': ('SAMBANOVA_API_KEY',),
        'snowflake': ('SNOWFLAKE_TOKEN',),
        'stav': ('STAV_API_KEY',),
        'system-one': ('SYSTEM_ONE_API_KEY',),
        'together': ('TOGETHER_API_KEY',),
        'typesafe': ('TYPESAFE_API_KEY',),
        'vercel': ('VERCEL_AI_GATEWAY_API_KEY', 'VERCEL_OIDC_TOKEN'),
        'vllm': ('VLLM_API_KEY',),
        'voyageai': ('VOYAGE_API_KEY',),
        'xai': ('XAI_API_KEY',),
        'zai': ('ZAI_API_KEY',),
    }
)
"""The environment variables that hold a secret of each model provider."""

SECRET_VARIABLES = frozenset(name for names in PROVIDER_SECRET_VARIABLES.values() for name in names)
"""The variables whose values an application masks in texts."""

# Command line tools of the same company need these: `aws`, `wrangler`, `gh`, `snow` and `vercel`.
MODEL_KEY_VARIABLES = SECRET_VARIABLES - {
    'AWS_ACCESS_KEY_ID',
    'AWS_SECRET_ACCESS_KEY',
    'AWS_SESSION_TOKEN',
    'CLOUDFLARE_API_TOKEN',
    'GITHUB_TOKEN',
    'SNOWFLAKE_TOKEN',
    'VERCEL_OIDC_TOKEN',
}
"""The variables that only a model provider needs. An application can remove them from the environment of commands."""
