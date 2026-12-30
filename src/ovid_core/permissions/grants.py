from abc import abstractmethod
from pathlib import Path, PurePosixPath
from typing import Protocol

from ovid_core.models import BaseModel
from ovid_core.permissions._commands import resolve_command_folders
from ovid_core.permissions._paths import is_workspace_path, resolve_rule_path
from ovid_core.tools.access import CallAccess, CommandAccess, PathAccess


# The name of a tool, and an exact command or a workspace folder in which the tool can change files.
type Grants = frozenset[tuple[str, str]]


class GrantStore(Protocol):
    """The stored "always allow" answers of the user. The application owns the storage.

    `load` returns only the grants of the workspace that the policy checks, because a subject does not name one.
    """

    @abstractmethod
    async def load(self) -> Grants: ...


class GrantOffer(BaseModel):
    """What an "always allow" answer stores: each subject gives one grant."""

    tool: str
    subjects: tuple[str, ...]


def find_grant_offer(tool: str, access: CallAccess, *, workspace: Path) -> GrantOffer | None:
    """Return the grants that cover exactly this call: its commands, or the folders of the files that it changes.

    `None` means that a grant cannot cover it: it has an expansion, or it reaches something outside the workspace.
    """
    if not access.complete or access.resources:
        return None
    if access.commands and not access.paths:
        subjects = _list_command_subjects(access.commands, workspace)
    elif access.paths and not access.commands and all(item.kind == 'write' for item in access.paths):
        subjects = _list_folder_subjects(access.paths, workspace)
    else:
        subjects = None

    return None if subjects is None else GrantOffer(tool=tool, subjects=subjects)


def _list_command_subjects(commands: tuple[CommandAccess, ...], workspace: Path) -> tuple[str, ...] | None:
    texts: list[str | None] = []
    for item in commands:
        folders, certain = resolve_command_folders(item, workspace), item.reading.certain
        if not certain or not all(is_workspace_path(folders[command.folder]) for command in certain):
            return None
        texts += [command.exact_text for command in certain]

    known = [text for text in texts if text is not None]
    return tuple(dict.fromkeys(known)) if len(known) == len(texts) else None


def _list_folder_subjects(paths: tuple[PathAccess, ...], workspace: Path) -> tuple[str, ...] | None:
    targets = [resolve_rule_path(item.path, workspace) for item in paths]
    known = [target for target in targets if target is not None and is_workspace_path(target)]
    return tuple(sorted({str(PurePosixPath(path).parent) for path in known})) if len(known) == len(targets) else None


def is_path_granted(tool: str, path: str, grants: Grants) -> bool:
    # A grant holds workspace folders only, so it never allows a path outside the workspace.
    return is_workspace_path(path) and any((tool, str(parent)) in grants for parent in PurePosixPath(path).parents)
