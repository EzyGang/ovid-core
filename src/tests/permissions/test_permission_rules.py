import sys
from pathlib import Path

import pytest

from ovid_core.permissions import BlockedCommand, CommandBlocklist, PermissionRule, Verdict
from ovid_core.permissions.rules import PermissionRules
from ovid_core.tools import CallAccess, PathAccess
from tests.support.permission_consumer import HARMLESS, UNKNOWN, read_files, run_command, search_folders, write_files


COMMAND_RULES = (
    PermissionRule(tool='bash', match='git status*', verdict='allow'),
    PermissionRule(tool='bash', match='git  push*', verdict='ask'),
    PermissionRule(tool='bash', match='npm * --force', verdict='deny'),
    PermissionRule(tool='bash', match='npm *', verdict='allow'),
    PermissionRule(tool='bash', match='kill *', verdict='allow'),
    PermissionRule(tool='bash', match='*curl*', verdict='deny'),
    PermissionRule(tool='bash', match='make*', path='docs/**', verdict='allow'),
)
PATH_RULES = (
    PermissionRule(tool='edit', path='docs/**', verdict='allow'),
    PermissionRule(tool='edit', path='secret/**', verdict='deny'),
    PermissionRule(tool='write', path='*.lock', verdict='ask'),
    PermissionRule(tool='write', match='*', verdict='deny'),
)
GRANTS = frozenset({('bash', 'rm -rf build'), ('edit', 'src')})
BLOCKLIST = CommandBlocklist(
    entries={
        'all': BlockedCommand('all', lambda command: command.program == 'kill' and '-1' in command.arguments),
    },
    unknown_values=('-1',),
)


def decide(folder: Path, rules: tuple[PermissionRule, ...], tool: str, access: CallAccess) -> Verdict | None:
    found = PermissionRules(rules, workspace=folder.resolve(), blocklist=BLOCKLIST).decide(tool, access, GRANTS)
    return None if found is None else found[0]


@pytest.mark.parametrize(
    ('access', 'verdict'),
    (
        (run_command('git status && git status -s'), 'allow'),
        (run_command('git status && rm -rf build'), 'allow'),
        (run_command('git status && rm -rf dist'), None),
        (run_command('sudo git status'), None),
        (run_command('git push origin'), 'ask'),
        (run_command('git status && curl x'), 'deny'),
        (run_command('GIT status'), None),
        (run_command('GIT status curl'), 'deny'),
        (run_command('make html', folder='docs/api'), 'allow'),
        (run_command('make html', folder='docs'), 'allow'),
        (run_command('make html'), None),
        (run_command('make html', folder='docs\0'), None),
        (run_command('rm -rf build', folder='..'), None),
        (run_command('git status $ARGS'), 'allow'),
        (run_command('git $ARGS'), None),
        (run_command('npm run $X --dry-run'), 'allow'),
        (run_command('npm run $X'), None),
        (run_command('kill 12'), 'allow'),
        (run_command('kill $X'), None),
        (HARMLESS, None),
    ),
)
def test_the_first_rule_that_matches_decides_each_command(
    tmp_path: Path, access: CallAccess, verdict: Verdict | None
) -> None:
    assert decide(tmp_path, COMMAND_RULES, 'bash', access) == verdict
    assert decide(tmp_path, COMMAND_RULES, 'other', access) is None


@pytest.mark.parametrize(
    ('text', 'folders', 'verdict'),
    (
        ('cd docs && make', ('.', 'docs'), 'allow'),
        ('cd docs && make', ('.', 'missing'), None),
        ('cd .. && make', ('.', '..'), None),
        ('cd $X && make', ('.', None), None),
        ('cd C:/other && rm build', ('.', 'C:/other'), None),
        ('cd docs && rm build', ('.', 'docs'), 'allow'),
        ('cd .. && rm build', ('.', '..'), None),
        # A reader that gives no folder shows only that the text changes it.
        ('cd docs && make', (), None),
        ('pushd docs && rm build', (), None),
        ('cd docs && rm build', (None, None), None),
        ('cd secret && ls', ('.', 'secret'), 'deny'),
        ('cd $X && ls', ('.', None), 'ask'),
    ),
)
def test_a_rule_with_a_path_and_a_grant_use_the_folder_after_cd(
    tmp_path: Path, text: str, folders: tuple[str | None, ...], verdict: Verdict | None
) -> None:
    (tmp_path / 'docs').mkdir()
    rules = (
        PermissionRule(match='ls', path='secret/**', verdict='deny'),
        *(PermissionRule(match=match, verdict='allow') for match in ('cd *', 'pushd *', 'ls')),
        PermissionRule(match='make', path='docs/**', verdict='allow'),
    )
    grants = frozenset({('bash', 'rm build')})

    found = PermissionRules(rules, workspace=tmp_path.resolve()).decide(
        'bash', run_command(text, folders=folders), grants
    )

    assert (None if found is None else found[0]) == verdict


@pytest.mark.parametrize(
    ('text', 'verdict'),
    (
        ('/bin/rm x', 'deny'),
        ('rm.exe x', 'deny'),
        ("'C:\\Tools\\RM.EXE' x", 'deny'),
        ('git -C . push', 'deny'),
        ('git -c user.name=x --no-pager --git-dir=.git --work-tree . push -f', 'deny'),
        ('/usr/bin/git push', 'deny'),
        ('/usr/bin/git $X', None),
        ('git -C lib $X', None),
        ('git -C lib log $X', 'allow'),
        ('git -C push log', 'allow'),
        ('git -C', 'allow'),
        ('tool -C . push', 'allow'),
        ('./ls x', None),
    ),
)
def test_a_deny_rule_sees_each_spelling_of_a_program_and_an_allow_rule_only_the_written_one(
    tmp_path: Path, text: str, verdict: Verdict | None
) -> None:
    rules = (
        PermissionRule(match='rm *', verdict='deny'),
        PermissionRule(match='git push*', verdict='deny'),
        *(PermissionRule(match=match, verdict='allow') for match in ('git *', '/usr/bin/git *', 'tool *', 'ls *')),
    )

    assert decide(tmp_path, rules, 'bash', run_command(text)) == verdict


@pytest.mark.parametrize(
    ('rule', 'expected'),
    (
        (PermissionRule(path='docs/**', verdict='allow'), None),
        (PermissionRule(tool='bash', path='docs/**', verdict='allow'), 'allow'),
        (PermissionRule(match='rm *', path='docs/**', verdict='allow'), 'allow'),
        (PermissionRule(path='docs/**', verdict='ask'), 'ask'),
        (PermissionRule(path='docs/**', verdict='deny'), 'deny'),
    ),
)
def test_an_allow_rule_for_files_covers_no_command(
    tmp_path: Path, rule: PermissionRule, expected: Verdict | None
) -> None:
    assert decide(tmp_path, (rule,), 'bash', run_command('rm -rf ../src', folder='docs')) == expected


@pytest.mark.parametrize(
    ('tool', 'access', 'verdict'),
    (
        ('edit', write_files('docs/a.md', 'src/lib/a.rs'), 'allow'),
        ('edit', write_files('docs/a.md', 'tests/a.rs'), None),
        ('edit', write_files('docs/a.md', 'secret/a'), 'deny'),
        ('edit', write_files('link/a.md'), 'deny'),
        ('edit', write_files('../a.md'), None),
        ('edit', write_files('docs/a\0.md'), None),
        ('edit', read_files('src/a.rs'), None),
        ('edit', read_files('docs/a.md'), 'allow'),
        ('write', write_files('uv.lock'), 'ask'),
        ('write', write_files('docs/a.md'), None),
        ('edit', UNKNOWN, 'ask'),
        ('edit', CallAccess(paths=(PathAccess(path='secret/a', kind='write'),)), 'deny'),
        ('edit', CallAccess(paths=(PathAccess(path='docs/a', kind='write'),)), 'ask'),
        ('other', UNKNOWN, None),
    ),
)
def test_each_path_needs_a_rule_or_a_grant_and_an_unknown_call_asks_when_a_rule_could_cover_it(
    tmp_path: Path, tool: str, access: CallAccess, verdict: Verdict | None
) -> None:
    (tmp_path / 'secret').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'secret')

    assert decide(tmp_path, PATH_RULES, tool, access) == verdict


@pytest.mark.parametrize(
    ('access', 'verdict'),
    (
        (search_folders('secret'), 'deny'),
        (search_folders('secret/sub'), 'deny'),
        (search_folders('.'), 'ask'),
        (search_folders('docs'), 'allow'),
        (search_folders('src'), None),
        (search_folders('keys'), 'ask'),
    ),
)
def test_a_search_asks_when_it_can_read_a_file_of_a_deny_rule(
    tmp_path: Path, access: CallAccess, verdict: Verdict | None
) -> None:
    rules = (
        PermissionRule(path='secret/**', verdict='deny'),
        PermissionRule(path='keys/*.pem', verdict='deny'),
        PermissionRule(path='docs/**', verdict='allow'),
    )

    assert decide(tmp_path, rules, 'grep', access) == verdict


@pytest.mark.parametrize(
    ('path', 'verdict'),
    (
        ('{outside}/secret/key', 'deny'),
        ('{outside}/SECRET/key', 'deny'),
        ('../outside/secret/key', 'deny'),
        ('{outside}/docs/a.md', 'allow'),
        ('{outside}/DOCS/a.md', None),
        ('{outside}/notes.txt', None),
        ('{outside}/real/a.md', 'ask'),
        ('{workspace}/notes.txt', 'allow'),
        ('notes.txt', 'allow'),
    ),
)
def test_an_absolute_rule_path_covers_only_paths_outside_the_workspace_and_a_grant_never_does(
    tmp_path: Path, path: str, verdict: Verdict | None
) -> None:
    workspace, outside = tmp_path.resolve() / 'workspace', tmp_path.resolve() / 'outside'
    (outside / 'real').mkdir(parents=True)
    (tmp_path / 'link').symlink_to(outside / 'real')
    rules = PermissionRules(
        (
            PermissionRule(path=f'{outside}/secret/**', verdict='deny'),
            PermissionRule(path=f'{outside}/docs/**', verdict='allow'),
            PermissionRule(path=f'{tmp_path}/link/**', verdict='ask'),
            PermissionRule(path='**', verdict='allow'),
        ),
        workspace=workspace,
    )

    found = rules.decide(
        'write', write_files(path.format(outside=outside, workspace=workspace)), frozenset({('write', str(outside))})
    )

    assert (None if found is None else found[0]) == verdict


@pytest.mark.parametrize(('verdict', 'expected'), (('deny', 'deny'), ('ask', 'ask'), ('allow', None)))
def test_a_deny_or_ask_rule_ignores_letter_case_and_unicode_form_and_an_allow_rule_keeps_them(
    tmp_path: Path, verdict: Verdict, expected: Verdict | None
) -> None:
    rule = PermissionRule(path='d\u00f3cs/**', verdict=verdict)

    assert decide(tmp_path, (rule,), 'edit', write_files('DO\u0301CS/a.md')) == expected


@pytest.mark.skipif(sys.platform != 'darwin', reason='Only macOS has firmlinks')
@pytest.mark.parametrize('exists', (True, False))
def test_a_second_name_of_a_folder_reaches_its_deny_rule(tmp_path: Path, exists: bool) -> None:
    root = tmp_path.resolve()
    vault = root / 'vault'
    if exists:
        vault.mkdir()
    access = write_files(f'/System/Volumes/Data{vault}/key.txt')
    outside = PermissionRules((PermissionRule(path=f'{vault}/**', verdict='deny'),), workspace=root / 'workspace')
    inside = PermissionRules((PermissionRule(path='vault/**', verdict='deny'),), workspace=root)

    found = [rules.decide('write', access) for rules in (outside, inside)]

    assert [item and item[0] for item in found] == ['deny', 'deny']


def test_a_grant_allows_without_a_rule_and_a_whole_call_rule_covers_a_call_without_entries(tmp_path: Path) -> None:
    rules = PermissionRules((PermissionRule(tool='safe', verdict='allow'),), workspace=tmp_path)

    granted = rules.decide('bash', run_command('rm -rf build'), GRANTS)
    safe = rules.decide('safe', HARMLESS)

    assert granted == ('allow', None)
    assert safe == ('allow', PermissionRule(tool='safe', verdict='allow'))
