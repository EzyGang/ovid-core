import pytest

from ovid_core.permissions import BlockedCommand, CommandBlocklist
from ovid_core.tools.commands import CommandReading, FileRedirect, PossibleCommand, ShellWord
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
    ('text', 'word'),
    (
        ('rm "$X"', '$X'),
        ('rm -f "$X"', '$X'),
        ('rm "${X:?}"', '${X:?}'),
        ('rm "$(find-it --all)"', '$(find-it --all)'),
        ('rm `find-it`', None),
        ('ls && rm "$@"', '$@'),
        ('rm "$X/"', '$X'),
        ('rm "$X/*"', '$X'),
        ('rm "$X/."', '$X'),
        ('rm "$X/.*"', '$X'),
        ('rm "${X}/[!.]*"', '${X}'),
        ('rm "$(find-it)/"', '$(find-it)'),
        ('rm "$(mktemp -d)/"', None),
        ('rm "$X/*.log"', None),
        ('rm "$X/build"', None),
        ('rm "$X.log"', None),
        ('rm "$(mktemp -d)"', None),
        ('rm "$(mktemp -d; echo /)"', '$(mktemp -d; echo /)'),
        ('rm build', None),
        ('echo "$X"', None),
        ('kill "$X"', None),
        ('$X "$Y"', None),
    ),
)
def test_only_an_unknown_value_with_no_name_after_it_asks(text: str, word: str | None) -> None:
    kill = BlockedCommand('kills all', lambda command: command.program == 'kill', asks_for_unknown=False)
    root = BlockedCommand(
        'removes the root',
        lambda command: (
            command.program == 'rm' and not {'/', '/*', '/.', '/.*', '/[!.]*'}.isdisjoint(command.arguments)
        ),
    )
    blocklist = CommandBlocklist(entries={'no-root': root, 'kill': kill}, unknown_values=('-1', '/'))

    question = blocklist.find_question(read(text))

    assert question == (
        None
        if word is None
        else f'the value of `{word}` is unknown, and the command can match the command blocklist entry '
        'no-root (removes the root)'
    )


def test_a_pattern_matches_the_complete_text() -> None:
    whole = PossibleCommand(texts=('cd lib && make all',), program='', arguments=())

    denial = CommandBlocklist(patterns=('cd * && make*',)).find_denial(CommandReading(possible=(whole,)))

    assert denial is not None


def test_the_target_of_a_redirect_is_no_argument_that_asks() -> None:
    target = ShellWord(text='$LOG', expansion='value')
    command = PossibleCommand(
        texts=('rm x > $LOG',),
        program='rm',
        arguments=('x', '>', '$LOG'),
        words=(ShellWord(text='rm', expansion='none'), ShellWord(text='x', expansion='none'), target),
        redirects=(FileRedirect(operator='>', target=target),),
    )

    blocklist = CommandBlocklist(entries=ENTRIES, unknown_values=('/',))

    assert blocklist.find_question(CommandReading(possible=(command,))) is None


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
