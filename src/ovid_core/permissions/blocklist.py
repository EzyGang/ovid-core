import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from ovid_core.permissions._commands import list_spelled_parts, list_spellings
from ovid_core.permissions._globs import can_globs_overlap, is_glob_match, split_command_glob
from ovid_core.tools.commands import CertainCommand, CommandReading, PossibleCommand, ShellWord


@dataclass(frozen=True, slots=True)
class BlockedCommand:
    """A blocklist entry for commands that a pattern cannot describe. `matches` gets each command of the text."""

    description: str
    matches: Callable[[PossibleCommand], bool]


@dataclass(frozen=True, slots=True, kw_only=True)
class CommandBlocklist:
    """Commands that never run, in every approval mode. The blocklist prevents accidents. It is no security boundary.

    The application supplies all entries. A pattern matches the complete text or one command of it, and `*` matches
    each text. A text that nobody can read is blocked too, because a command of an entry can hide in it.
    `unknown_values` lists the values to try for a word that the shell expands. When an entry matches with one of them,
    no rule and no grant allows the command. `denial` is the text for the model, and `{entry}` becomes the entry.
    """

    entries: Mapping[str, BlockedCommand] = field(default_factory=dict)
    patterns: tuple[str, ...] = ()
    unknown_values: tuple[str, ...] = ()
    denial: str = (
        'Command blocked by the command blocklist entry {entry}.\n'
        'It is blocked in every approval mode.\n'
        'Do not run it again in another form.\n'
        'If the task needs it, ask the user to run it in their own terminal.'
    )

    def find_denial(self, reading: CommandReading) -> str | None:
        """Return the text for the model when an entry matches."""
        if reading.possible is None:
            return self._format_denial('`command-limit`', str(reading.incomplete_reason))

        for name, entry in self.entries.items():
            if any(map(entry.matches, reading.possible)):
                return self._format_denial(name, entry.description)
        texts = [text.lower() for item in reading.possible for text in list_spellings(item)] if self.patterns else []
        for pattern in self.patterns:
            segments = split_command_glob(pattern.lower())
            if any(is_glob_match(segments, text) for text in texts):
                return self._format_denial(f'`{pattern}`', 'deny pattern')
        return None

    def can_block(self, command: CertainCommand) -> bool:
        """Return true when an entry matches for some value of the expansions in the command."""
        item = PossibleCommand(
            texts=(command.text,),
            program=command.program,
            arguments=tuple(value for word in command.words[1:] for value in self._list_values(word)),
        )
        possible = [[part.lower() for part in parts] for parts in list_spelled_parts(command)]
        return any(entry.matches(item) for entry in self.entries.values()) or any(
            can_globs_overlap(split_command_glob(pattern.lower()), parts)
            for pattern in self.patterns
            for parts in possible
        )

    def _format_denial(self, entry: str, description: str) -> str:
        return self.denial.replace('{entry}', f'{entry} ({description})')

    def _list_values(self, word: ShellWord) -> tuple[str, ...]:
        # A glob at the root or in a home folder can name a protected folder, and `~name` is the home folder of a user.
        is_open_path = word.expansion == 'pattern' and re.fullmatch(r'~[^/].*|[~/].*[*?\[(].*', word.text, re.DOTALL)
        return self.unknown_values if word.expansion == 'value' or is_open_path else (word.text,)
