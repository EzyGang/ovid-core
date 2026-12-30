"""What a shell command runs, as data. A shell tool reads the command, and a check needs no parser."""

import shlex
from typing import Literal

from pydantic import Field

from ovid_core.models import BaseModel


_FOLDER_TEXT = (
    'The folder where the command runs, relative to the folder of the call. None when the reader does not tell it. '
    'Then a check uses the folder of the call only when the text has no command such as `cd`.'
)


class ShellWord(BaseModel):
    """A word after quote removal.

    With an expansion, `text` keeps the source of the expansion, and the shell can pass another text, no word, or many
    words. `expansion` is the last kind in this order that the word contains:

    - `pattern`: a glob, a tilde or braces.
    - `value`: the value of a parameter, a number, or the output of commands that the reader also lists.
    - `other`: an expansion that can run or change something that the reader does not list, or a process substitution.
    """

    text: str
    expansion: Literal['none', 'pattern', 'value', 'other']

    @property
    def is_known(self) -> bool:
        return self.expansion == 'none'


class FileRedirect(BaseModel):
    operator: Literal['<', '>', '>>', '<>', '>|', '<&', '>&', '&>', '&>>']
    target: ShellWord


class PossibleCommand(BaseModel):
    """A command that the text can run, for a check that denies or asks.

    A launcher such as `sudo` gives one entry for itself and one for its command. Each text that a shell reads also
    gives one entry for the complete text, without a program.
    """

    texts: tuple[str, ...] = Field(
        description='The command as written, and from its program on. Empty when the text only implies the arguments, '
        'as after `cd`.'
    )
    program: str = Field(description='The program without its folder, in lower case.')
    arguments: tuple[str, ...] = Field(description='The arguments, then each redirect as its operator and its target.')
    words: tuple[ShellWord, ...] = Field(default=(), description='The words as written, with the assignments.')
    redirects: tuple[FileRedirect, ...] = ()
    folder: str | None = Field(default=None, description=_FOLDER_TEXT)
    has_input: bool = Field(default=False, description='The command reads a pipe or a here-text as its input.')


class CertainCommand(BaseModel):
    """A command whose program is known for sure, for a check that allows. An argument can have an expansion."""

    words: tuple[ShellWord, ...] = Field(min_length=1)
    folder: str | None = Field(default=None, description=_FOLDER_TEXT)

    @property
    def program(self) -> str:
        """The program without its folder, in lower case."""
        return get_program(self.words[0].text)

    @property
    def exact_text(self) -> str | None:
        """The only text that the command can have, or `None` when it has an expansion."""
        return shlex.join(word.text for word in self.words) if all(word.is_known for word in self.words) else None

    @property
    def text(self) -> str:
        """The words, with a NUL character for each unknown word, so only a wildcard of a pattern covers it."""
        return ' '.join(word.text if word.is_known else '\0' for word in self.words)

    @property
    def known_parts(self) -> list[str]:
        """The parts of the text around the unknown words. Each unknown word can become another text or nothing."""
        # An expansion can give no word, and then its space is also not there.
        return self.text.replace(' \0', '\0').split('\0')


class CommandReading(BaseModel):
    """What a command text runs. A denial needs `possible`, and an approval needs `certain`."""

    possible: tuple[PossibleCommand, ...] | None = Field(
        default=None,
        description='Each command that the text can run, at each depth, or None when the reader cannot follow it. The '
        'shell can still run such a text, so a check must refuse it or ask.',
    )
    certain: tuple[CertainCommand, ...] = Field(
        default=(), description='All commands of the text, or nothing when it does not show for sure what runs.'
    )
    incomplete_reason: str | None = Field(default=None, description='Why `possible` is None.')


def get_program(word: str) -> str:
    return word.replace('\\', '/').rpartition('/')[2].lower().removesuffix('.exe')
