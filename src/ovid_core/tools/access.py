import os
from pathlib import PurePath
from typing import Literal, Self

from pydantic import model_validator

from ovid_core.models import BaseModel
from ovid_core.tools.commands import CommandReading


class PathAccess(BaseModel):
    """A file or a folder that a call reaches. A relative path starts at the workspace root.

    `search` reads the folder and everything in it.
    """

    path: str
    kind: Literal['read', 'write', 'search']


class CommandAccess(BaseModel):
    """A shell command that a call runs. It starts in `folder`, and a `cd` in it can change the folder.

    `paths` holds each path that a word or a redirect of the command can name. A path that a program or an expansion
    makes at run time is not there. `searched` holds each folder that a program such as `grep -r` or `rm -r` reads or
    changes with everything in it. A check handles it the same as the kind `search` of a `PathAccess`.
    """

    folder: str = '.'
    reading: CommandReading
    paths: tuple[str, ...] = ()
    searched: tuple[str, ...] = ()


class ResourceAccess(BaseModel):
    """A resource that a call reads by its URL. `asks` tells that the application wants a question before the read."""

    scheme: str
    url: str
    asks: bool = False


class CallAccess(BaseModel):
    """What one tool call reaches, as its tool declares it before the call starts.

    The default is unknown, and no check handles an unknown call as harmless.
    With `complete`, the lists name everything, so a complete access without entries declares a harmless call.
    A tool that can name only a part of what it reaches gives that part without `complete`. A command that its reader
    cannot follow is such a case.
    """

    complete: bool = False
    paths: tuple[PathAccess, ...] = ()
    commands: tuple[CommandAccess, ...] = ()
    resources: tuple[ResourceAccess, ...] = ()

    @model_validator(mode='after')
    def validate_complete(self) -> Self:
        if self.complete and any(command.reading.possible is None for command in self.commands):
            raise ValueError('an access with a command that nobody can read is not complete')
        return self


def normalize_path_text(path: str) -> str:
    """Return `path` as a tool reads it that takes `\\` for `/` and removes each `..` of an absolute path as text.

    After a symbolic link, the file system gives such a `..` another meaning.
    """
    separators = path.replace('\\', '/')
    if not separators.startswith('/') and not PurePath(separators).is_absolute():
        return separators
    return PurePath(os.path.abspath(separators)).as_posix()
