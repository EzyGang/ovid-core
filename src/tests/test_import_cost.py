import subprocess
import sys


def test_an_application_without_a_claude_model_does_not_load_the_anthropic_sdk() -> None:
    source = (
        'import sys, ovid_core, ovid_core.adapters.pydantic_ai, ovid_core.server; print("anthropic" in sys.modules)'
    )

    assert _run_python(source) == 'False\n'


def test_the_default_provider_registry_loads_no_provider_sdk() -> None:
    source = """
import sys
from unittest.mock import Mock
from ovid_core.authentication import create_default_provider_registry
from ovid_core.codex import MemoryCodexTokenStore

registry = create_default_provider_registry(
    api_key_store=Mock(),
    codex_auth=Mock(),
    codex_store=MemoryCodexTokenStore(),
    http_client=Mock(),
    model_factory=Mock(),
)
providers = {definition.id for definition in registry.definitions}
assert {'anthropic', 'bedrock', 'cohere', 'google', 'groq', 'huggingface', 'mistral', 'xai'} <= providers
sdks = {'anthropic', 'boto3', 'cohere', 'google.genai', 'groq', 'huggingface_hub', 'mistralai', 'xai_sdk'}
print(sorted(sdks & sys.modules.keys()))
"""

    assert _run_python(source) == '[]\n'


def _run_python(source: str) -> str:
    return subprocess.run((sys.executable, '-c', source), capture_output=True, text=True, check=True).stdout
