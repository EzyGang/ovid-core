import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from ovid_core.permissions._commands import list_spelled_parts, list_spellings
from ovid_core.permissions._globs import can_globs_overlap, is_glob_match, split_command_glob
from ovid_core.tools.commands import CertainCommand, CommandReading, PossibleCommand, ShellWord


# The output of `mktemp` is a new path, so it never names a folder that an entry protects. `rest` holds a `/` and a glob
# without a name, which are the root when the value is empty.
_UNKNOWN_WORD = re.compile(
    r'(\$(\w+|[@*]|\{[^{}]*\}|\((?!mktemp\b[^;&|]*\)(/|$)).*\))|`[^`]*`)(?P<rest>/+\.{0,2}([*?]|\[[^\]/]+\])*/*)?',
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class BlockedCommand:
    """A blocklist entry for commands that a pattern cannot describe. `matches` gets each command of the text.

    With `asks_for_unknown`, a command asks in each approval mode when one of the `unknown_values` in the place of an
    argument that is only a variable or a substitution makes the entry match. An argument such as `$X/` or `$X/*` counts
    too, because it is the root when `X` is empty. Set it to false for an entry that would
    ask for normal commands, for example for `kill "$PID"`.
    """

    description: str
    matches: Callable[[PossibleCommand], bool]
    asks_for_unknown: bool = True


@dataclass(frozen=True, slots=True, kw_only=True)
class CommandBlocklist:
    """Commands that never run, in every approval mode. The blocklist prevents accidents. It is no security boundary.

    The application supplies all entries. A pattern matches the complete text or one command of it, and `*` matches
    each text. A text that nobody can read is blocked too, because a command of an entry can hide in it.
    `unknown_values` lists the values to try for a word that the shell expands. When an entry matches with one of them,
    no rule and no grant allows the command, and `BlockedCommand.asks_for_unknown` tells when it asks in each mode.
    `denial` is the text for the model, and `{entry}` becomes the entry.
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

    def find_question(self, reading: CommandReading) -> str | None:
        """Return why only the user can answer the command: an entry matches for some value that nobody knows."""
        entries = {name: entry for name, entry in self.entries.items() if entry.asks_for_unknown}
        for item in reading.possible or ():
            found = (_UNKNOWN_WORD.fullmatch(word.text) for word in item.words if not word.is_known)
            unknown = {match[0]: match['rest'] or '' for match in found if match is not None}
            count = len(item.arguments) - 2 * len(item.redirects)
            arguments = item.arguments[:count]
            word = next((argument for argument in arguments if argument in unknown), None)
            if word is None:
                continue
            for value in self.unknown_values:
                filled = tuple(
                    (unknown[argument] or value) if argument in unknown else argument for argument in arguments
                )
                command = item.model_copy(update={'arguments': filled})
                name = next((name for name, entry in entries.items() if entry.matches(command)), None)
                if name is not None:
                    variable = word.removesuffix(unknown[word])
                    return (
                        f'the value of `{variable}` is unknown, and the command can match the command blocklist entry '
                        f'{name} ({entries[name].description})'
                    )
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
