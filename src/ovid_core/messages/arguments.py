from pydantic import JsonValue


def cut_strings(value: JsonValue, *, max_chars: int) -> JsonValue:
    if isinstance(value, str):
        return value[:max_chars]
    if isinstance(value, list):
        return [cut_strings(item, max_chars=max_chars) for item in value]
    if isinstance(value, dict):
        return {key: cut_strings(item, max_chars=max_chars) for key, item in value.items()}

    return value
