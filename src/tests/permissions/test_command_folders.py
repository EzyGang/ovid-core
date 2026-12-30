from pathlib import Path

import pytest

from ovid_core.permissions import PermissionRule, Verdict
from ovid_core.permissions.rules import PermissionRules
from tests.support.permission_consumer import run_command


@pytest.mark.parametrize(
    ('text', 'folders', 'verdict'),
    (
        ('cd docs && make', ('.', 'docs'), 'allow'),
        ('cd docs && make', ('.', 'missing'), None),
        ('cd .. && make', ('.', '..'), None),
        ('cd $X && make', ('.', None), None),
        ('cd C:/other && rm build', ('.', 'C:/other'), None),
        ('cd C:other && rm build', ('.', 'C:other'), None),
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
