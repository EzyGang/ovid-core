from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from ovid_core.hooks import Deny, RequireApproval
from ovid_core.permissions import (
    ApprovalMode,
    BlockedCommand,
    CommandBlocklist,
    PermissionPolicy,
    PermissionRequest,
    PermissionRule,
    SessionAnswers,
)
from ovid_core.tools import CallAccess, CommandAccess, DeferredToolRequest, PathAccess, ResourceAccess, ToolApproval
from ovid_core.tools.commands import CommandReading
from tests.support.permission_consumer import (
    CONVERSATION,
    HARMLESS,
    UNKNOWN,
    build_request,
    read_files,
    run_command,
    write_files,
)


MODES: tuple[ApprovalMode, ...] = ('yolo', 'write', 'ask', 'always_ask')
STATIC = ToolApproval(required=True, reason='Needs review', metadata={'risk': 'high'})
PAGE = CallAccess(complete=True, resources=(ResourceAccess(scheme='https', url='https://x.test', asks=True),))
NOTE = CallAccess(complete=True, resources=(ResourceAccess(scheme='note', url='note://1'),))
BLOCKLIST = CommandBlocklist(entries={'halt': BlockedCommand('stops', lambda command: command.program == 'halt')})
UNREADABLE = CallAccess(commands=(CommandAccess(reading=CommandReading(incomplete_reason='too deep')),))
QUESTION = RequireApproval(reason='The hook asks', metadata={'source': 'hook'})


def describe(decision: Deny | RequireApproval | None) -> str:
    if decision is None:
        return 'run'
    return 'deny' if isinstance(decision, Deny) else 'ask'


@pytest.mark.parametrize(
    ('request_', 'asking'),
    (
        (build_request(HARMLESS), ()),
        (build_request(read_files('a.txt', '/etc/hosts')), ()),
        (build_request(NOTE), ()),
        (build_request(UNKNOWN), ('write', 'ask', 'always_ask')),
        (build_request(run_command('ls')), ('write', 'ask', 'always_ask')),
        (build_request(write_files('a.txt')), ('ask', 'always_ask')),
        (build_request(write_files('a.txt', '../a.txt')), ('write', 'ask', 'always_ask')),
        (build_request(write_files('a\0.txt')), ('write', 'ask', 'always_ask')),
        (build_request(PAGE), ('ask', 'always_ask')),
        (build_request(HARMLESS, approval=STATIC), ('write', 'ask', 'always_ask')),
        (build_request(write_files('a.txt'), approval=STATIC), ('ask', 'always_ask')),
        (build_request(HARMLESS, question=QUESTION), MODES),
        (build_request(UNKNOWN, source='mcp', capability_id='demo'), ('write', 'ask', 'always_ask')),
        (build_request(UNKNOWN, source='mcp', capability_id='trusted'), ()),
    ),
)
def test_each_mode_asks_for_its_kinds_of_calls(
    tmp_path: Path, request_: PermissionRequest, asking: tuple[ApprovalMode, ...]
) -> None:
    policies = {
        mode: PermissionPolicy(workspace=tmp_path, mode=mode, trusted_servers=frozenset({'trusted'})) for mode in MODES
    }
    refusing = PermissionPolicy(workspace=tmp_path, refusal='No user.', trusted_servers=frozenset({'trusted'}))

    decisions = {mode: describe(policy.decide(request_)) for mode, policy in policies.items()}

    assert decisions == {mode: 'ask' if mode in asking else 'run' for mode in MODES}
    assert refusing.decide(request_) == (Deny(message='No user.') if 'ask' in asking else None)


@pytest.mark.parametrize(
    ('request_', 'reason', 'metadata'),
    (
        (build_request(HARMLESS, approval=STATIC), 'Needs review', {'risk': 'high'}),
        (
            build_request(HARMLESS, approval=STATIC, question=QUESTION),
            'The hook asks',
            {'risk': 'high', 'source': 'hook'},
        ),
        (build_request(UNKNOWN), 'The tool does not declare what it reaches', {}),
        (build_request(PAGE), None, {'scheme': 'https', 'url': 'https://x.test'}),
        (
            build_request(UNKNOWN, source='mcp', capability_id='demo'),
            'Use the MCP server demo',
            {'mcp_server': 'demo'},
        ),
        (build_request(run_command('ls -a')), None, {'grant': {'tool': 'tool', 'subjects': ['ls -a']}}),
    ),
)
def test_a_question_tells_the_reason_and_the_facts_for_the_user(
    tmp_path: Path, request_: PermissionRequest, reason: str | None, metadata: dict[str, object]
) -> None:
    decision = PermissionPolicy(workspace=tmp_path).decide(request_)

    assert decision == RequireApproval(reason=reason, metadata=metadata)


@pytest.mark.parametrize('mode', MODES)
def test_the_blocklist_and_a_deny_rule_deny_in_each_mode_and_after_an_approval(
    tmp_path: Path, mode: ApprovalMode
) -> None:
    rules = (
        PermissionRule(match='git push*', verdict='deny'),
        PermissionRule(match='*', verdict='allow'),
        PermissionRule(tool='closed', verdict='deny'),
    )
    policy = PermissionPolicy(workspace=tmp_path, mode=mode, rules=rules, blocklist=BLOCKLIST)
    requests = (
        build_request(run_command('ls && halt'), is_approved=True),
        build_request(run_command('/usr/bin/git -C lib push origin'), is_approved=True),
        build_request(UNKNOWN, tool='closed', source='mcp', capability_id='demo', is_approved=True),
    )

    denials = [policy.decide(request) for request in requests]

    assert [denial.message.splitlines()[0] for denial in denials if isinstance(denial, Deny)] == [
        'Command blocked by the command blocklist entry halt (stops).',
        'Call denied by the permission rule { match = "git push*", verdict = "deny" }.',
        'Call denied by the permission rule { tool = "closed", verdict = "deny" }.',
    ]
    assert policy.decide(build_request(run_command('ls'))) is None
    assert policy.decide(build_request(run_command('sudo ls'), is_approved=True)) is None


@pytest.mark.parametrize(
    ('mode', 'answers'),
    (
        ('yolo', ['run', 'run', 'run', 'ask']),
        ('write', ['ask', 'run', 'run', 'ask']),
        ('ask', ['ask', 'run', 'run', 'ask']),
        ('always_ask', ['ask', 'run', 'run', 'ask']),
    ),
)
def test_ask_and_allow_rules_decide_before_the_mode_and_a_restricted_folder_before_them(
    tmp_path: Path, mode: ApprovalMode, answers: list[str]
) -> None:
    rules = (
        PermissionRule(tool='edit', path='asked/**', verdict='ask'),
        PermissionRule(tool='edit', path='**', verdict='allow'),
        PermissionRule(tool='safe', verdict='allow'),
    )
    policy = PermissionPolicy(
        workspace=tmp_path, mode=mode, rules=rules, rule_names={'rewrite': 'edit'}, restricted_folders=('secret',)
    )
    requests = (
        build_request(write_files('asked/a.txt'), tool='edit'),
        build_request(write_files('a.txt'), tool='rewrite'),
        build_request(UNKNOWN, tool='safe'),
        build_request(write_files('secret/a.txt'), tool='edit'),
    )

    decisions = [policy.decide(request) for request in requests]

    assert [describe(decision) for decision in decisions] == answers
    folder = str(tmp_path.resolve() / 'secret')
    assert decisions[-1] == RequireApproval(
        reason=f'Restricted folder: {folder}', metadata={'restricted_folder': folder}
    )


def test_only_a_whole_call_rule_covers_an_mcp_tool_and_no_rule_allows_it(tmp_path: Path) -> None:
    rules = (
        PermissionRule(path='secret/**', verdict='deny'),
        PermissionRule(tool='asked', verdict='ask'),
        PermissionRule(verdict='allow'),
    )
    policy = PermissionPolicy(workspace=tmp_path, rules=rules, trusted_servers=frozenset({'trusted'}))

    def decide(tool: str, server: str) -> str:
        return describe(policy.decide(build_request(UNKNOWN, tool=tool, source='mcp', capability_id=server)))

    assert (decide('other', 'demo'), decide('asked', 'trusted'), decide('other', 'trusted')) == ('ask', 'ask', 'run')


def test_a_run_without_a_user_denies_each_question_and_names_a_restricted_folder(tmp_path: Path) -> None:
    policy = PermissionPolicy(workspace=tmp_path, mode='yolo', restricted_folders=('secret',), refusal='No user.')

    restricted = policy.decide(build_request(read_files('secret/key'), approval=STATIC))
    asked = PermissionPolicy(workspace=tmp_path, restricted_folders=('secret',)).decide(
        build_request(read_files('secret/key'), approval=STATIC)
    )

    assert isinstance(restricted, Deny)
    assert 'is a restricted folder, and a non-interactive session cannot ask' in restricted.message
    assert isinstance(asked, RequireApproval)
    assert asked.reason == 'Needs review'
    assert policy.decide(build_request(HARMLESS, question=QUESTION)) == Deny(message='No user.')


def test_a_session_answer_covers_the_tool_in_the_modes_that_store_answers(tmp_path: Path) -> None:
    answers = SessionAnswers()
    call = DeferredToolRequest(tool_call_id='1', tool_name='bash', arguments={}, kind='approval')
    answers.remember(CONVERSATION, call)
    rules = (PermissionRule(match='git push*', verdict='ask'),)
    ls, push = build_request(run_command('ls'), tool='bash'), build_request(run_command('git push'), tool='bash')

    def decide(mode: ApprovalMode, request: PermissionRequest, refusal: str | None = None) -> str:
        policy = PermissionPolicy(workspace=tmp_path, mode=mode, rules=rules, answers=answers, refusal=refusal)
        return describe(policy.decide(request))

    assert [decide(mode, ls) for mode in MODES] == ['run', 'run', 'run', 'ask']
    assert [decide(mode, push) for mode in MODES] == ['run', 'ask', 'ask', 'ask']
    assert decide('ask', ls, refusal='No user.') == 'deny'


@pytest.mark.parametrize(
    ('mode', 'request_', 'loads', 'answer'),
    (
        ('ask', build_request(run_command('ls'), tool='bash'), 1, 'run'),
        ('write', build_request(run_command('ls'), tool='bash'), 1, 'run'),
        ('always_ask', build_request(run_command('ls'), tool='bash'), 0, 'ask'),
        ('yolo', build_request(run_command('ls'), tool='bash'), 0, 'run'),
        ('ask', build_request(run_command('ls'), tool='bash', is_approved=True), 0, 'run'),
        ('ask', build_request(read_files('a.txt'), tool='bash'), 0, 'run'),
    ),
)
async def test_check_reads_the_stored_grants_only_when_one_can_answer(
    tmp_path: Path, mocker: MockerFixture, mode: ApprovalMode, request_: PermissionRequest, loads: int, answer: str
) -> None:
    store = mocker.Mock(load=mocker.AsyncMock(return_value=frozenset({('bash', 'ls')})))
    policy = PermissionPolicy(workspace=tmp_path, mode=mode, grants=store)

    decision = await policy.check(request_)

    assert (describe(decision), store.load.await_count) == (answer, loads)


@pytest.mark.parametrize(('mode', 'offered'), (('write', True), ('ask', True), ('always_ask', False)))
def test_only_a_mode_that_stores_answers_offers_a_grant(tmp_path: Path, mode: ApprovalMode, offered: bool) -> None:
    decision = PermissionPolicy(workspace=tmp_path, mode=mode).decide(build_request(run_command('ls')))

    assert isinstance(decision, RequireApproval)
    assert ('grant' in decision.metadata) == offered


@pytest.mark.parametrize(('target', 'answer'), (('{outside}', 'ask'), ('build', 'run')))
def test_a_grant_covers_a_command_only_in_a_workspace_folder_after_cd(tmp_path: Path, target: str, answer: str) -> None:
    target = target.format(outside=tmp_path)
    request = build_request(run_command(f'cd {target} && make', folders=('.', target)))
    grants = frozenset({('tool', f'cd {target}'), ('tool', 'make')})

    decision = PermissionPolicy(workspace=tmp_path / 'workspace').decide(request, grants)

    assert describe(decision) == answer
    assert not isinstance(decision, RequireApproval) or 'grant' not in decision.metadata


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


def test_a_mixed_access_is_no_workspace_change(tmp_path: Path) -> None:
    mixed = CallAccess(
        complete=True,
        commands=run_command('ls').commands,
        paths=(PathAccess(path='a.txt', kind='write'),),
    )
    policy = PermissionPolicy(workspace=tmp_path, mode='write')

    decision = policy.decide(build_request(mixed))

    assert decision == RequireApproval()
