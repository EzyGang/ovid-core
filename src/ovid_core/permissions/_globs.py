from collections.abc import Sequence


def is_glob_match(segments: Sequence[str], text: str) -> bool:
    """Match `text` against a pattern split on `*`. A `*` also matches `/`."""
    # The first place of each literal segment is always a valid choice, so the match needs no backtracking.
    if len(segments) == 1:
        return text == segments[0]
    first, *middle, last = segments
    end = len(text) - len(last)
    if end < len(first) or not text.startswith(first) or not text.endswith(last):
        return False

    position = len(first)
    for segment in middle:
        position = text.find(segment, position, end)
        if position < 0:
            return False
        position += len(segment)
    return True


def can_globs_overlap(first: Sequence[str], second: Sequence[str]) -> bool:
    """Return true when a text exists that matches both patterns, each split on `*`."""
    if len(first) == 1:
        return is_glob_match(second, first[0])
    if len(second) == 1:
        return is_glob_match(first, second[0])
    # A `*` in each pattern can take the middle of the other one, so only the ends can exclude each other.
    starts = first[0].startswith(second[0]) or second[0].startswith(first[0])
    return starts and (first[-1].endswith(second[-1]) or second[-1].endswith(first[-1]))


def split_command_glob(pattern: str) -> list[str]:
    return ' '.join(pattern.split()).split('*')
