import os
from pathlib import Path, PurePath

from ovid_core.permissions._globs import can_globs_overlap, is_glob_match
from ovid_core.permissions._paths import LocatedPath, fold_path_text, format_rule_path


class RulePath:
    """The `path` of a rule, ready to match the paths of `resolve_rule_path`.

    An absolute rule path matches only a path outside the workspace, and a relative one only a workspace path.
    With `exact`, letter case and Unicode form count, so an allow rule never covers more than the user wrote. A deny or
    ask rule ignores both, so a file system that ignores them cannot make it weaker.
    The constructor follows symbolic links, so it reads the file system.
    """

    def __init__(self, path: str, *, workspace: Path, exact: bool) -> None:
        expanded = os.path.expanduser(path)
        self._is_absolute = PurePath(expanded).is_absolute()
        if self._is_absolute:
            expanded = expanded.replace('\\', '/')
        literal = expanded.split('*', 1)[0]
        prefix = literal[: literal.rfind('/') + 1]
        folder = workspace / prefix
        if self._is_absolute:
            # A call path has its symbolic links resolved, so the literal folder of an absolute path needs the same.
            folder = folder.resolve()
            expanded = folder.as_posix().removesuffix('/') + expanded[len(prefix) - 1 :]
        self._workspace = workspace
        self._exact = exact
        self._folder = folder
        self._segments = self._fold(expanded).split('*')

    def matches(self, path: str) -> bool:
        return self._is_absolute == PurePath(path).is_absolute() and is_glob_match(self._segments, self._fold(path))

    def matches_file(self, path: str) -> bool:
        if self.matches(path):
            return True
        if self._exact:
            return False
        # The path can name the folder of the rule in another way, and a deny or ask rule must also see that name.
        renamed = LocatedPath(self._workspace / path).align(LocatedPath(self._folder))
        return self.matches(format_rule_path(renamed, self._workspace))

    def can_match_below(self, folder: str) -> bool:
        """Tell whether a file in `folder`, at each depth, can match."""
        if LocatedPath(self._folder).is_inside(LocatedPath(self._workspace / folder)):
            return True
        scope = [self._fold(build_folder_scope(folder)), '']
        return self._is_absolute == PurePath(folder).is_absolute() and can_globs_overlap(self._segments, scope)

    def _fold(self, text: str) -> str:
        return text if self._exact else fold_path_text(text)


def build_folder_scope(folder: str) -> str:
    """Return the start of each path in `folder`, so `docs/**` also matches the folder `docs` itself."""
    return '' if folder == '.' else f'{folder.removesuffix("/")}/'
