from pathlib import Path

import pytest
from pydantic import ValidationError

from ovid_core.tools import CallAccess, CommandAccess
from ovid_core.tools.access import normalize_path_text
from ovid_core.tools.commands import CertainCommand, CommandReading, ShellWord


def test_the_default_access_is_unknown_and_an_unread_command_is_never_complete() -> None:
    unread = CommandAccess(reading=CommandReading(incomplete_reason='too deep'))

    assert CallAccess(commands=(unread,)).complete is False
    assert CallAccess().complete is False
    with pytest.raises(ValidationError, match='a command that nobody can read'):
        CallAccess(complete=True, commands=(unread,))


def test_a_path_text_keeps_its_folder_and_loses_backslashes_and_absolute_parents(tmp_path: Path) -> None:
    root = tmp_path.as_posix()

    texts = [normalize_path_text(path) for path in ('docs\\a.md', '../a.md', f'{root}/x/../a.md')]

    assert texts == ['docs/a.md', '../a.md', f'{root}/a.md']


def test_a_command_with_an_expansion_has_no_exact_text() -> None:
    known, value = ShellWord(text='a b', expansion='none'), ShellWord(text='$X', expansion='value')
    program = ShellWord(text='/usr/bin/GIT.exe', expansion='none')

    exact, open_ = CertainCommand(words=(program, known)), CertainCommand(words=(program, value, known))

    assert (exact.program, exact.exact_text, exact.known_parts) == (
        'git',
        "/usr/bin/GIT.exe 'a b'",
        ['/usr/bin/GIT.exe a b'],
    )
    assert (open_.exact_text, open_.text) == (None, '/usr/bin/GIT.exe \0 a b')
    assert open_.known_parts == ['/usr/bin/GIT.exe', ' a b']
