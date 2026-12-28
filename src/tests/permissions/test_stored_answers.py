from pathlib import Path

import pytest
from pydantic import JsonValue

from ovid_core.permissions import GrantOffer, SessionAnswers
from ovid_core.permissions.grants import find_grant_offer
from ovid_core.runtime import ConversationId
from ovid_core.tools import CallAccess, DeferredToolRequest, ResourceAccess
from tests.support.permission_consumer import CONVERSATION, UNKNOWN, read_files, run_command, write_files


def build_question(tool: str, metadata: dict[str, JsonValue] | None = None) -> DeferredToolRequest:
    return DeferredToolRequest(tool_call_id='call', tool_name=tool, arguments={}, kind='approval', metadata=metadata)


def test_a_session_answer_covers_one_tool_and_scope_in_one_conversation() -> None:
    answers = SessionAnswers()
    answers.remember(CONVERSATION, build_question('bash'))
    answers.remember(CONVERSATION, build_question('read', {'scheme': 'https', 'url': 'https://x.test'}))
    answers.remember(CONVERSATION, build_question('peek', {'mcp_server': 'demo'}))

    covered = [
        answers.covers(CONVERSATION, tool, metadata)
        for tool, metadata in (
            ('bash', {}),
            ('edit', {}),
            ('read', {'scheme': 'https', 'url': 'https://other.test'}),
            ('read', {'scheme': 'docs'}),
            ('peek', {'mcp_server': 'demo'}),
            ('peek', {'mcp_server': 'other'}),
            ('peek', {}),
        )
    ]

    assert covered == [True, False, True, False, True, False, False]
    assert not answers.covers(ConversationId.new(), 'bash', {})


def test_an_answer_for_a_child_run_covers_the_tools_of_its_calls_and_never_the_next_child_run() -> None:
    answers = SessionAnswers()
    calls: list[JsonValue] = [
        {'tool_name': 'bash', 'arguments': {}, 'reason': None, 'metadata': None},
        {'tool_name': 'read', 'arguments': {}, 'reason': None, 'metadata': {'scheme': 'https'}},
        'broken',
    ]
    metadata: dict[str, JsonValue] = {'child_run': {'calls': calls}}

    answers.remember(CONVERSATION, build_question('task', metadata))

    assert answers.covers(CONVERSATION, 'bash', {})
    assert answers.covers(CONVERSATION, 'read', {'scheme': 'https'})
    assert not answers.covers(CONVERSATION, 'read', {})
    assert not answers.covers(CONVERSATION, 'task', metadata)
    assert not answers.covers(CONVERSATION, 'task', {})


@pytest.mark.parametrize(
    ('access', 'subjects'),
    (
        (run_command('git status && LS -A && git status'), ('git status', 'LS -A')),
        (run_command("rm 'a b'"), ("rm 'a b'",)),
        (run_command('make', folder='docs'), ('make',)),
        (run_command('make', folder='..'), None),
        (run_command('ls *.py'), None),
        (run_command('sudo ls'), None),
        (write_files('docs/a.md', 'src/b/c.md', 'docs/b.md'), ('docs', 'src/b')),
        (write_files('a.md'), ('.',)),
        (write_files('a.md', '/etc/hosts'), None),
        (read_files('a.md'), None),
        (CallAccess(complete=True), None),
        (UNKNOWN, None),
        (CallAccess(complete=True, resources=(ResourceAccess(scheme='https', url='https://x.test'),)), None),
        (CallAccess(complete=True, commands=run_command('ls').commands, paths=write_files('a').paths), None),
    ),
)
def test_an_offer_covers_exactly_the_commands_or_the_folders_of_a_workspace_call(
    tmp_path: Path, access: CallAccess, subjects: tuple[str, ...] | None
) -> None:
    offer = find_grant_offer('tool', access, workspace=tmp_path.resolve())

    assert offer == (None if subjects is None else GrantOffer(tool='tool', subjects=subjects))
