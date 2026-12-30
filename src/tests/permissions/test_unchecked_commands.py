from pathlib import Path

import pytest

from ovid_core.hooks import Deny, RequireApproval
from ovid_core.permissions import (
    ApprovalMode,
    BlockedCommand,
    CommandBlocklist,
    PermissionPolicy,
    PermissionRule,
    SessionAnswers,
)
from ovid_core.tools import CallAccess, CommandAccess, DeferredToolRequest
from ovid_core.tools.commands import CommandReading
from tests.support.permission_consumer import CONVERSATION, build_request, describe, run_command


MODES: tuple[ApprovalMode, ...] = ('yolo', 'write', 'ask', 'always_ask')
UNREADABLE = CallAccess(commands=(CommandAccess(reading=CommandReading(incomplete_reason='too deep')),))


@pytest.mark.parametrize(('target', 'answer'), (('{outside}', 'ask'), ('build', 'run')))
def test_a_grant_covers_a_command_only_in_a_workspace_folder_after_cd(tmp_path: Path, target: str, answer: str) -> None:
    target = target.format(outside=tmp_path)
    request = build_request(run_command(f'cd {target} && make', folders=('.', target)))
    grants = frozenset({('tool', f'cd {target}'), ('tool', 'make')})

    decision = PermissionPolicy(workspace=tmp_path / 'workspace').decide(request, grants)

    assert describe(decision) == answer
    assert not isinstance(decision, RequireApproval) or 'grant' not in decision.metadata


@pytest.mark.parametrize('mode', MODES)
def test_a_command_with_an_unknown_value_that_can_match_an_entry_asks_in_each_mode(
    tmp_path: Path, mode: ApprovalMode
) -> None:
    entry = BlockedCommand('deletes', lambda command: command.program == 'rm' and '/' in command.arguments)
    blocklist = CommandBlocklist(entries={'root': entry}, unknown_values=('/',))
    rules = (PermissionRule(match='*', verdict='allow'),)
    policy = PermissionPolicy(workspace=tmp_path, mode=mode, rules=rules, blocklist=blocklist)
    refusing = PermissionPolicy(workspace=tmp_path, mode=mode, rules=rules, blocklist=blocklist, refusal='No user.')

    request = build_request(run_command('rm "$X"'))

    assert (describe(policy.decide(request)), describe(refusing.decide(request))) == ('ask', 'deny')
    assert mode != 'yolo' or policy.decide(build_request(run_command('rm "$X/build"'))) is None
    assert policy.decide(build_request(run_command('echo "$X"'))) is None


@pytest.mark.parametrize('mode', MODES)
def test_a_command_that_a_deny_rule_cannot_check_asks_in_each_mode_and_is_denied_without_a_user(
    tmp_path: Path, mode: ApprovalMode
) -> None:
    answers = SessionAnswers()
    answers.remember(
        CONVERSATION, DeferredToolRequest(tool_call_id='1', tool_name='tool', arguments={}, kind='approval')
    )
    rules = (PermissionRule(match='git push*', verdict='deny'),)
    policy = PermissionPolicy(workspace=tmp_path, mode=mode, rules=rules, answers=answers)
    refusing = PermissionPolicy(workspace=tmp_path, mode=mode, rules=rules, refusal='No user.')

    asked, denied = policy.decide(build_request(UNREADABLE)), refusing.decide(build_request(UNREADABLE))

    fact = 'obody can tell whether the command breaks the permission rule { match = "git push*", verdict = "deny" }'
    assert asked == RequireApproval(reason=f'N{fact}')
    assert isinstance(denied, Deny)
    assert denied.message.startswith(f'Call denied: n{fact}, and a non-interactive session')
    assert policy.decide(build_request(UNREADABLE, is_approved=True)) is None


@pytest.mark.parametrize(
    'rule',
    (
        PermissionRule(verdict='allow'),
        PermissionRule(match='git push*', verdict='ask'),
        PermissionRule(tool='other', match='git push*', verdict='deny'),
    ),
)
def test_an_unreadable_command_runs_in_yolo_mode_when_no_deny_rule_can_cover_it(
    tmp_path: Path, rule: PermissionRule
) -> None:
    rules = (rule, *((PermissionRule(match='x', verdict='deny'),) if rule.verdict == 'allow' else ()))
    policy = PermissionPolicy(workspace=tmp_path, mode='yolo', rules=rules)

    assert policy.decide(build_request(UNREADABLE)) is None
