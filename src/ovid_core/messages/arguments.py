from collections.abc import Callable

from pydantic import JsonValue


def cut_strings(value: JsonValue, *, max_chars: int, redact: Callable[[str], str] = str) -> JsonValue:
    """Redact before the cut, because a cut could leave a part of a secret."""
    if isinstance(value, str):
        return redact(value)[:max_chars]
    if isinstance(value, list):
        return [cut_strings(item, max_chars=max_chars, redact=redact) for item in value]
    if isinstance(value, dict):
        return {redact(key): cut_strings(item, max_chars=max_chars, redact=redact) for key, item in value.items()}

    return value
