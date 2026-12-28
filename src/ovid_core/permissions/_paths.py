"""The functions here read the file system, so their callers run them off the event loop."""

import os
import re
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import suppress
from functools import cached_property
from pathlib import Path, PurePath
from urllib.parse import unquote

from pydantic import JsonValue

from ovid_core.tools.access import normalize_path_text


_SCHEME = re.compile(r'([a-z][a-z0-9+.-]+)://', re.IGNORECASE)
# In `file:///C:/a`, the slash before the drive is not a part of the path. A host can only be this computer.
_FILE_URL_START = re.compile(r'(?:localhost(?=/))?(?:/(?=[a-z]:))?', re.IGNORECASE)
_LINE_SELECTOR = re.compile(r':[0-9][0-9,+-]*$')
# The common systems open no longer path, and the check of a longer text can take seconds.
_MAX_PATH_CHARS = 4_096


def resolve_path(path: str, workspace: Path) -> Path | None:
    """Follow the symbolic links in `path` as the file system does, or return `None` when the path is not valid."""
    # Windows resolves a path with one of these characters, and only a later use of the result fails.
    try:
        is_valid = b'\0' not in path.encode()
    except UnicodeEncodeError:
        is_valid = False
    return (workspace / path).resolve() if is_valid else None


def resolve_rule_path(path: str, workspace: Path) -> str | None:
    """Return `path` as POSIX text for the rules, or `None` when the path is not valid.

    A path in `workspace` is relative to it. A path outside `workspace` is absolute, so the two forms never match.
    On Windows, an absolute path starts with a drive, such as `C:/`, and a relative path never has a drive.
    """
    target = resolve_path(path, workspace)
    return None if target is None else format_rule_path(target, workspace)


def format_rule_path(target: Path, workspace: Path) -> str:
    return target.relative_to(workspace).as_posix() if target.is_relative_to(workspace) else target.as_posix()


def is_workspace_path(path: str | None) -> bool:
    """Tell whether a path in the form of `resolve_rule_path` is valid and in the workspace."""
    return path is not None and not PurePath(path).is_absolute()


def list_argument_paths(arguments: Mapping[str, JsonValue]) -> Iterator[str]:
    """Return each text in the argument values of a call that its tool does not describe.

    Only the tool knows which text is a path and how it reads the path, so the result has each common reading.
    """
    for value in arguments.values():
        for text in _list_texts(value):
            for name in dict.fromkeys((text, unquote(text))) if len(text) <= _MAX_PATH_CHARS else ():
                yield from list_text_paths(name)


def list_text_paths(text: str) -> Iterator[str]:
    """Return the paths that a text can name. A URL names one only with the scheme `file`."""
    scheme = _SCHEME.match(text)
    if scheme is None:
        texts = (text,)
    elif scheme[1].lower() == 'file':
        rest = text[scheme.end() :]
        texts = (rest, _FILE_URL_START.sub('', rest, count=1))
    else:
        return
    parts = (part for item in texts for part in (item, *(piece.strip() for piece in item.split(';'))))
    names = dict.fromkeys(name for part in parts for name in (part, _LINE_SELECTOR.sub('', part)) if name)
    for name in names:
        path = os.path.expanduser(name)
        yield from dict.fromkeys((path, normalize_path_text(path)))


class LocatedPath:
    """A path without symbolic links, with the device and the inode of each parent that exists.

    One folder can have several names that are not symbolic links: a macOS firmlink such as
    `/System/Volumes/Data/Users`, a bind mount, or another Unicode form. Only the device and the inode show that they
    are the same folder. The object reads them once, so it must not outlive one check.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    @cached_property
    def _names(self) -> dict[tuple[int, int], Path]:
        names: dict[tuple[int, int], Path] = {}
        for name in (self.path, *self.path.parents):
            with suppress(OSError):
                status = name.stat()
                names[status.st_dev, status.st_ino] = name
        return names

    def align(self, folder: LocatedPath) -> Path:
        """Return the path with the names that `folder` uses for the parents that both share."""
        names = folder._names
        return next(
            (
                names[identity] / self.path.relative_to(parent)
                for identity, parent in self._names.items()
                if identity in names
            ),
            self.path,
        )

    def is_inside(self, folder: LocatedPath) -> bool:
        parent = Path(fold_path_text(str(folder.path)))
        return any(Path(fold_path_text(str(path))).is_relative_to(parent) for path in (self.path, self.align(folder)))


def fold_path_text(text: str) -> str:
    """Remove the differences of letter case and Unicode form, which the default file systems of macOS ignore."""
    return unicodedata.normalize('NFC', text.lower())


def _list_texts(value: JsonValue) -> Iterator[str]:
    match value:
        case str():
            yield value
        case list():
            for item in value:
                yield from _list_texts(item)
        case dict():
            for item in value.values():
                yield from _list_texts(item)
        case _:
            pass
