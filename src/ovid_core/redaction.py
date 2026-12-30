import json
import os
import re
import tempfile
from bisect import bisect_left
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from pathlib import Path
from threading import Lock
from typing import Self

from pydantic import JsonValue

from ovid_core.credentials.environment import SECRET_VARIABLES


# A shorter value matches ordinary text too often to replace it.
_MIN_CHARS = 8


class SecretRedactor:
    """Replace each known secret value in a text with a label.

    One object can serve all agents of an application. A value that the application adds later applies at once.
    """

    def __init__(self, values: Iterable[tuple[str, str]] = ()) -> None:
        self._known = _KnownValues.build({})
        self._lock = Lock()
        self.update(values)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str], *, extra_names: Iterable[str] = ()) -> Self:
        """Know the keys of the model providers and the values of `extra_names`, when the environment has them."""
        names = sorted(SECRET_VARIABLES.union(extra_names))

        return cls((name, environment[name]) for name in names if name in environment)

    def update(self, values: Iterable[tuple[str, str]]) -> None:
        """Add pairs of a name and a value. The first name of a value stays, and no value goes away."""
        with self._lock:
            labels = dict(self._known.labels)
            for name, value in values:
                for form in _list_forms(value):
                    labels.setdefault(form, f'[secret: {name}]')
            if len(labels) > len(self._known.labels):
                self._known = _KnownValues.build(labels)

    def redact(self, text: str) -> str:
        return self._known.replace(text)

    def redact_json(self, value: JsonValue) -> JsonValue:
        """Redact each string and each object key."""
        if isinstance(value, str):
            return self._known.replace(value)
        if isinstance(value, list):
            return [self.redact_json(item) for item in value]
        if isinstance(value, dict):
            return {self._known.replace(key): self.redact_json(item) for key, item in value.items()}

        return value

    def redact_cut(self, text: str, *, start: bool = False, end: bool = False) -> str:
        """Also replace the part of a value that a cut left at the start or at the end of the text.

        A part under 6 characters stays, because it matches ordinary text too often.
        """
        known = self._known
        text = known.replace(text)
        if end and (found := known.heads.find_open_part(text)) and len(text) - found[0] >= 6:
            text = f'{text[: found[0]]}{known.labels[found[1]]}'
        if start and (found := known.tails.find_open_part(text[::-1])) and len(text) - found[0] >= 6:
            text = f'{known.labels[found[1][::-1]]}{text[len(text) - found[0] :]}'

        return text

    def find_label(self, text: str) -> str | None:
        """Return the first label in the text that stands for a known value. A text with it does not have the value."""
        places = ((text.find(label), label) for label in set(self._known.labels.values()))

        return min((place for place in places if place[0] >= 0), default=(0, None))[1]

    def redact_file(self, path: Path) -> None:
        """Replace a UTF-8 file with its redacted text. The new file is readable only by the owner."""
        stream = StreamRedactor(self)
        descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
        try:
            with (
                os.fdopen(descriptor, 'w', encoding='utf-8', errors='surrogateescape', newline='') as target,
                path.open(encoding='utf-8', errors='surrogateescape', newline='') as source,
            ):
                for chunk in iter(partial(source.read, 1_048_576), ''):
                    target.write(stream.feed(chunk))
                target.write(stream.flush())
            Path(name).replace(path)
        except BaseException:
            Path(name).unlink()
            raise


class StreamRedactor:
    """Redact a text that arrives in pieces, also when two pieces split a value.

    It holds the end of the text back while a value can still continue there.
    """

    def __init__(self, redactor: SecretRedactor) -> None:
        self._redactor = redactor
        self._held = ''

    def feed(self, text: str) -> str:
        """Return the redacted text that no later piece can change."""
        known = self._redactor._known
        text = f'{self._held}{text}'
        end = known.find_settled_end(text)
        self._held = text[end:]

        return known.replace(text[:end])

    def flush(self) -> str:
        """Return the rest at the end of the text."""
        held, self._held = self._held, ''

        return self._redactor.redact(held)


@dataclass(frozen=True, slots=True)
class _ValueIndex:
    """Find where a value starts in a text, also when the text ends before the value.

    `starts` matches one character when this and the next characters fit the value positions, so a scan of ordinary
    text stays inside the regular expression engine.
    """

    ordered: tuple[str, ...]
    starts: re.Pattern[str]
    longest: int

    @classmethod
    def build(cls, values: Iterable[str]) -> Self:
        ordered = tuple(sorted(values))
        pattern = '' if ordered else r'(?!)'
        for position in reversed(range(_MIN_CHARS if ordered else 0)):
            chars = ''.join(sorted({re.escape(value[position]) for value in ordered}))
            pattern = f'[{chars}](?={pattern}|\\Z)' if pattern else f'[{chars}]'

        return cls(ordered, re.compile(pattern), max(map(len, ordered), default=1))

    def find_open_part(self, text: str) -> tuple[int, str] | None:
        """Return where the longest part of a value at the end of the text starts, and that value."""
        for match in self.starts.finditer(text, max(0, len(text) - self.longest + 1)):
            part = text[match.start() :]
            index = bisect_left(self.ordered, part)
            # An equal value is complete, but the next value in the order can still continue it.
            index += self.ordered[index : index + 1] == (part,)
            if any(value.startswith(part) for value in self.ordered[index : index + 1]):
                return match.start(), self.ordered[index]

        return None


@dataclass(frozen=True, slots=True)
class _KnownValues:
    labels: dict[str, str]
    heads: _ValueIndex
    tails: _ValueIndex
    by_start: dict[str, tuple[str, ...]]

    @classmethod
    def build(cls, labels: dict[str, str]) -> Self:
        heads = _ValueIndex.build(labels)
        # The longest value goes first, so a value that contains another value is replaced whole.
        by_start = {
            start: tuple(sorted(values, key=len, reverse=True))
            for start, values in groupby(heads.ordered, key=lambda value: value[:_MIN_CHARS])
        }

        return cls(labels, heads, _ValueIndex.build(value[::-1] for value in labels), by_start)

    def list_matches(self, text: str) -> Iterator[tuple[int, str]]:
        end = 0
        for match in self.heads.starts.finditer(text):
            start = match.start()
            if start < end:
                continue
            for value in self.by_start.get(text[start : start + _MIN_CHARS], ()):
                if text.startswith(value, start):
                    yield start, value
                    end = start + len(value)
                    break

    def replace(self, text: str) -> str:
        if self.heads.starts.search(text) is None:
            return text

        parts: list[str] = []
        end = 0
        for start, value in self.list_matches(text):
            # The text keeps its number of lines, so a line window stays correct.
            label = '\n'.join([self.labels[value]] * (value.count('\n') + 1))
            parts.extend((text[end:start], label))
            end = start + len(value)

        return ''.join((*parts, text[end:])) if parts else text

    def find_settled_end(self, text: str) -> int:
        found = self.heads.find_open_part(text)
        if found is None:
            return len(text)

        # A complete value can end with the start of another value. It must stay whole.
        ends = (start + len(value) for start, value in self.list_matches(text) if start < found[0] < start + len(value))
        return next(ends, found[0])


def _list_forms(value: str) -> Iterator[str]:
    """Return the texts that show the value: whole, line by line, and as a part of a JSON string.

    A tool can put a prefix before each line of a key file, so each long line of a value counts as a value. The marker
    lines of a PEM file are public.
    """
    lines = [line.strip() for line in value.splitlines()]
    shortest = 2 * _MIN_CHARS if len(lines) > 1 else _MIN_CHARS
    parts = [value] if len(value) >= _MIN_CHARS else []
    parts.extend(line for line in lines if len(line) >= shortest and not line.startswith('-----'))
    for part in parts:
        yield from (part, json.dumps(part)[1:-1], json.dumps(part, ensure_ascii=False)[1:-1])
