import pytest

from ovid_core.permissions import BlockedCommand, CommandBlocklist
from ovid_core.tools.commands import CommandReading
from tests.support.permission_consumer import run_command


ENTRIES = {
    'no-root': BlockedCommand('removes the root', lambda command: command.program == 'rm' and '/' in command.arguments),
}


def read(text: str) -> CommandReading:
    return run_command(text).commands[0].reading


@pytest.mark.parametrize(
    ('text', 'entry'),
    (
        ('ls && rm /', 'no-root (removes the root)'),
        ('GIT  Push origin --force', '`git  push*--force` (deny pattern)'),
        ('/usr/bin/git -C lib push --force', '`git  push*--force` (deny pattern)'),
        ('git push --force origin', None),
        ('ls', None),
        ('aba', None),
        ('abba', '`ab*ba` (deny pattern)'),
        ('axc', None),
        ('axbxc', '`a*b*c` (deny pattern)'),
        ('make', '`make` (deny pattern)'),
    ),
)
def test_an_entry_or_a_pattern_blocks_a_command_of_the_text(text: str, entry: str | None) -> None:
    blocklist = CommandBlocklist(
        entries=ENTRIES, patterns=('git  push*--force', 'ab*ba', 'a*b*c', 'make'), denial='Blocked by {entry}.'
    )

    assert blocklist.find_denial(read(text)) == (None if entry is None else f'Blocked by {entry}.')


def test_a_text_that_nobody_can_read_is_blocked_without_an_entry() -> None:
    denial = CommandBlocklist().find_denial(CommandReading(incomplete_reason='too deep'))

    assert denial is not None
    assert denial.startswith('Command blocked by the command blocklist entry `command-limit` (too deep).\n')


@pytest.mark.parametrize(
    ('text', 'blocked'),
    (
        ('rm $X', True),
        ('rm /us*', True),
        ('rm src/*', False),
        ('rm x', False),
        ('git $X', True),
        ('git status $X', False),
        ('/usr/bin/git -C lib $X', True),
        ('git push', True),
        ('make $X', True),
        ('make all', False),
    ),
)
def test_an_expansion_counts_as_each_unknown_value(text: str, blocked: bool) -> None:
    blocklist = CommandBlocklist(entries=ENTRIES, patterns=('git push*', 'make clean'), unknown_values=('/',))
    [command] = read(text).certain

    assert blocklist.can_block(command) is blocked
