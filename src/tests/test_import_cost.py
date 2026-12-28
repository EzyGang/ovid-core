import subprocess
import sys


def test_an_application_without_a_claude_model_does_not_load_the_anthropic_sdk() -> None:
    source = (
        'import sys, ovid_core, ovid_core.adapters.pydantic_ai, ovid_core.server; print("anthropic" in sys.modules)'
    )

    result = subprocess.run((sys.executable, '-c', source), capture_output=True, text=True, check=True)

    assert result.stdout == 'False\n'
