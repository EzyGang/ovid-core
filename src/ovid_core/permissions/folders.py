import os
from collections.abc import Iterable, Mapping
from functools import cached_property
from pathlib import Path

from pydantic import JsonValue

from ovid_core.permissions._paths import LocatedPath, list_argument_paths, list_text_paths, resolve_path
from ovid_core.tools.access import CallAccess


class RestrictedFolders:
    """Folders where each call that reaches a path in them asks the user, in every approval mode.

    A search also asks when its root holds a restricted folder, because it reads into the folder. This also applies to a
    command that searches or copies a folder with everything in it.
    A command asks for each path that its text can name. A call that its tool does not describe completely, such as the
    call of an MCP tool, asks for each text in its arguments that names a path in the folder.
    A path that a program or an expansion makes at run time stays hidden, so this check is no security boundary.
    """

    def __init__(self, entries: tuple[str, ...], *, workspace: Path) -> None:
        self._entries = entries
        self._workspace = workspace

    @cached_property
    def _folders(self) -> tuple[Path, ...]:
        # Resolution reads the file system, so it runs on first use, which its callers run off the event loop.
        return tuple((self._workspace / os.path.expanduser(entry)).resolve() for entry in self._entries)

    def find(self, access: CallAccess, arguments: Mapping[str, JsonValue]) -> str | None:
        """Return the first restricted folder that the call reaches, or `None`."""
        if not self._entries:
            return None

        paths = [item.path for item in access.paths if item.kind != 'search']
        paths += [path for command in access.commands for path in (command.folder, *command.paths)]
        paths += [path for resource in access.resources for path in list_text_paths(resource.url)]
        if not access.complete:
            paths += list_argument_paths(arguments)
        targets = self._locate(paths)
        searched = [item.path for item in access.paths if item.kind == 'search']
        roots = self._locate((*searched, *(path for command in access.commands for path in command.searched)))
        return next(
            (
                str(folder.path)
                for folder in map(LocatedPath, self._folders)
                if any(target.is_inside(folder) for target in (*targets, *roots))
                or any(folder.is_inside(root) for root in roots)
            ),
            None,
        )

    def _locate(self, paths: Iterable[str]) -> list[LocatedPath]:
        # A tool can declare `~` as the model wrote it, and only the tool knows whether it means the home folder.
        names = dict.fromkeys(name for path in paths for name in (path, os.path.expanduser(path)))
        resolved = (resolve_path(name, self._workspace) for name in names)
        return [LocatedPath(path) for path in resolved if path is not None]
