import re
from collections.abc import Collection

from genai_prices.data_snapshot import get_snapshot


def find_newer_models(*, provider: str, known: Collection[str]) -> tuple[str, ...]:
    """Find the models of the price list that continue a known model line with a higher version.

    The price list does not tell whether a model can chat or call tools, so a model of an unknown line stays out.
    """
    try:
        priced = get_snapshot().find_provider(None, provider, None).models
    except LookupError:
        return ()

    newest: dict[str, tuple[int, ...]] = {}
    for name in known:
        line, version = _split_version(name)
        newest[line] = max(newest.get(line, ()), version)

    newer: list[str] = []
    for model in priced:
        line, version = _split_version(model.id)
        if line in newest and version > newest[line]:
            newer.append(model.id)
    return tuple(newer)


def _split_version(name: str) -> tuple[str, tuple[int, ...]]:
    # Longer numbers are dates, and a letter after the number makes it a size or a variant, as in `27b` and `gpt-4o`.
    match = re.search(r'(?<![\d.])\d{1,2}(?:[.-]\d{1,2})*(?![\w.])', name)
    if match is None:
        return name, ()

    line = f'{name[: match.start()]}{name[match.end() :]}'.removesuffix('-preview')
    return line, tuple(int(part) for part in re.split('[.-]', match[0]))
