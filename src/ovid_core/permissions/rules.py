import json
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field

from ovid_core.models import BaseModel
from ovid_core.permissions._commands import list_spelled_parts, list_spellings, resolve_command_folders
from ovid_core.permissions._globs import can_globs_overlap, is_glob_match, split_command_glob
from ovid_core.permissions._paths import fold_path_text, is_workspace_path, resolve_rule_path
from ovid_core.permissions._patterns import RulePath, build_folder_scope
from ovid_core.permissions.blocklist import CommandBlocklist
from ovid_core.permissions.grants import Grants, is_path_granted
from ovid_core.tools.access import CallAccess, CommandAccess, PathAccess
from ovid_core.tools.commands import CertainCommand, PossibleCommand


type Verdict = Literal['allow', 'ask', 'deny']
type _Rules = Sequence[tuple[PermissionRule, RulePath | None]]
# A rule with its `match` split on `*`, and its verdict in the folder of the command.
type _CommandPatterns = Sequence[tuple[list[str], PermissionRule, Verdict]]
# The verdict of each rule that matched a part of the call, and whether the rules and the grants allow the whole part.
type _Checked = tuple[Sequence[tuple[Verdict, PermissionRule]], bool]


class PermissionRule(BaseModel):
    """A rule of the application or of its user. In one command or one path, the first rule that matches decides.

    `tool` names a tool, and `None` covers each tool. In the patterns, `*` matches each text, also `/`.
    `match` is a pattern for one command. `path` is a pattern for a file that the call reads or writes, relative to the
    workspace or absolute. For a command, `path` matches the folder where it runs, because no rule can see the files
    that a command reaches. An `allow` rule with only a `path` covers no command: a command in that folder can also
    change files in other places. Add `tool` or `match` to allow commands in a folder.
    A rule without `match` and `path` covers each call of the tool.
    """

    label: ClassVar[str] = 'permission rule'

    tool: str | None = Field(default=None, min_length=1)
    match: str | None = Field(default=None, min_length=1)
    path: str | None = Field(default=None, min_length=1)
    verdict: Verdict

    def format_fields(self) -> str:
        fields = (f'{name} = {json.dumps(value)}' for name, value in self.model_dump(exclude_none=True).items())
        return f'{{ {", ".join(fields)} }}'

    def format_denial(self) -> str:
        return (
            f'Call denied by the {self.label} {self.format_fields()}.\n'
            'Do not run it again in another form.\n'
            'If the task needs it, ask the user to do it or to change the rule.'
        )


class PermissionRules:
    """Rules in the order of the application, for the calls in one workspace.

    `decide` reads the file system, so an async caller runs it in a worker thread.
    """

    def __init__(
        self, rules: tuple[PermissionRule, ...], *, workspace: Path, blocklist: CommandBlocklist | None = None
    ) -> None:
        self._rules = rules
        self._workspace = workspace
        self._blocklist = blocklist

    @cached_property
    def _located(self) -> _Rules:
        # Expansion and symbolic link resolution read the file system, so they run on first use in `decide`.
        return tuple(
            (
                rule,
                None
                if rule.path is None
                else RulePath(rule.path, workspace=self._workspace, exact=rule.verdict == 'allow'),
            )
            for rule in self._rules
        )

    def decide(
        self, tool: str, access: CallAccess, grants: Grants = frozenset()
    ) -> tuple[Verdict, PermissionRule | None] | None:
        """Return the verdict and its rule. A verdict without a rule comes from the grants.

        `None` means that no rule asks or denies, and that the rules and grants do not allow each command and path.
        """
        rules = [(rule, path) for rule, path in self._located if rule.tool in (None, tool)]
        checked = [self._check_command(rules, tool, command, grants) for command in access.commands]
        checked += [self._check_path(rules, tool, path, grants) for path in access.paths]
        if not checked or not access.complete:
            checked.append(_check_call(rules, access))

        found = [item for items, _ in checked for item in items]
        for verdict in ('deny', 'ask'):
            decision = next((item for item in found if item[0] == verdict), None)
            if decision is not None:
                return decision
        return next(iter(found), ('allow', None)) if all(is_allowed for _, is_allowed in checked) else None

    def find_unchecked_denial(self, tool: str, access: CallAccess) -> PermissionRule | None:
        """Return the first `deny` rule that a command can break because its reader cannot follow the text."""
        if all(command.reading.possible is not None for command in access.commands):
            return None
        rules = (rule for rule in self._rules if rule.tool in (None, tool))
        first = next(
            (rule for rule in rules if rule.verdict == 'deny' or (rule.match is None and rule.path is None)), None
        )
        # A rule for the whole call before the `deny` rule already decides over each command.
        return first if first is not None and first.verdict == 'deny' else None

    def _check_command(self, rules: _Rules, tool: str, command: CommandAccess, grants: Grants) -> _Checked:
        folders = resolve_command_folders(command, self._workspace)
        patterns = {
            # A `cd` to a folder that does not exist fails, and the next command can run in the folder before it.
            name: _list_patterns(
                rules,
                folder,
                is_sure=folder is not None and (name in (None, '.') or (self._workspace / folder).is_dir()),
            )
            for name, folder in folders.items()
        }
        # The deny and ask rules also see the whole command and each payload, the same as the command blocklist.
        found = [_find_rule(patterns[item.folder], item) for item in command.reading.possible or ()]
        certain = command.reading.certain
        return (
            [match for match in found if match is not None],
            bool(certain)
            and all(
                # A grant applies only in the workspace that stored it, so it never allows a command outside of it.
                (is_workspace_path(folders[item.folder]) and (tool, item.exact_text) in grants)
                or self._is_allowed(patterns[item.folder], item)
                for item in certain
            ),
        )

    def _is_allowed(self, patterns: _CommandPatterns, command: CertainCommand) -> bool:
        if self._blocklist is not None and self._blocklist.can_block(command):
            return False
        spellings = list_spelled_parts(command)
        for segments, rule, _ in patterns:
            if rule.verdict == 'allow':
                if is_glob_match(segments, command.text):
                    return True
            # A deny or ask rule before the allow rule wins when some value of an expansion matches it.
            elif any(can_globs_overlap(segments, [_fold(rule, part) for part in parts]) for parts in spellings):
                return False
        return False

    def _check_path(self, rules: _Rules, tool: str, access: PathAccess, grants: Grants) -> _Checked:
        path = resolve_rule_path(access.path, self._workspace)
        if path is None:
            return (), False
        is_search = access.kind == 'search'
        name = build_folder_scope(path) if is_search else path
        for rule, pattern in rules:
            if rule.match is not None:
                continue
            if pattern is None or pattern.matches_file(name):
                return ((rule.verdict, rule),), rule.verdict == 'allow'
            # The search can read a file of the rule, but it can also find nothing there.
            if is_search and rule.verdict != 'allow' and pattern.can_match_below(path):
                return (('ask', rule),), False
        return (), access.kind == 'write' and is_path_granted(tool, path, grants)


def _check_call(rules: _Rules, access: CallAccess) -> _Checked:
    """Decide over a call that names nothing or not everything. A rule that nobody can check asks."""
    for rule, _ in rules:
        if rule.match is None and rule.path is None:
            return ((rule.verdict, rule),), rule.verdict == 'allow'
        if not access.complete and rule.verdict != 'allow':
            return (('ask', rule),), False
    return (), False


def _list_patterns(rules: _Rules, folder: str | None, *, is_sure: bool) -> _CommandPatterns:
    """Return the rules that apply to a command in `folder`. A `deny` rule asks when nobody knows the folder."""
    patterns: list[tuple[list[str], PermissionRule, Verdict]] = []
    for rule, path in rules:
        verdict = rule.verdict
        if path is not None:
            if verdict == 'allow' and (not is_sure or (rule.tool is None and rule.match is None)):
                continue
            if folder is None:
                verdict = 'ask'
            elif not path.matches(build_folder_scope(folder)):
                continue
        patterns.append((split_command_glob(_fold(rule, rule.match or '*')), rule, verdict))
    return patterns


def _find_rule(patterns: _CommandPatterns, command: PossibleCommand) -> tuple[Verdict, PermissionRule] | None:
    spellings = list_spellings(command)
    for segments, rule, verdict in patterns:
        # An allow rule covers only the written form, because another program can have the same name.
        texts = command.texts if rule.verdict == 'allow' else spellings
        if any(is_glob_match(segments, _fold(rule, text)) for text in texts):
            return verdict, rule
    return None


def _fold(rule: PermissionRule, text: str) -> str:
    # A deny or ask rule ignores letter case and Unicode form, so a file system that ignores them cannot make it weaker.
    # An allow rule keeps both, so it never covers more than the user wrote.
    return text if rule.verdict == 'allow' else fold_path_text(text)
