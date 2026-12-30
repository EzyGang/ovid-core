from collections.abc import Sequence

from ovid_core.tools.commands import CertainCommand, PossibleCommand, ShellWord


def list_spellings(command: PossibleCommand) -> tuple[str, ...]:
    """Return the texts of a command that a pattern to deny or ask compares.

    They also show `/bin/rm x` and `rm.exe x` as `rm x`, and `git -C lib push` as `git push`.
    """
    # A command without a text is one that the text only implies, and its written form is another entry.
    if not command.program or not command.texts:
        return command.texts
    program, arguments = command.program, command.arguments
    skipped = _count_git_options(program, arguments)
    return tuple(
        dict.fromkeys((*command.texts, ' '.join((program, *arguments)), ' '.join((program, *arguments[skipped:]))))
    )


def list_spelled_parts(command: CertainCommand) -> tuple[list[str], ...]:
    """Return `known_parts` for the written form of a command and for its form with only the name of the program."""
    program, arguments = command.program, command.words[1:]
    skipped = _count_git_options(program, [word.text for word in arguments])
    name = ShellWord(text=program, expansion='none')
    return tuple(
        spelling.known_parts
        for spelling in (command, *(CertainCommand(words=(name, *rest)) for rest in (arguments, arguments[skipped:])))
    )


def _count_git_options(program: str, arguments: Sequence[str]) -> int:
    """Return the number of words between `git` and its subcommand."""
    index = 0
    while program == 'git' and index < len(arguments) and arguments[index].startswith('-'):
        has_value = arguments[index] in (
            '-C',
            '-c',
            '--attr-source',
            '--config-env',
            '--git-dir',
            '--namespace',
            '--super-prefix',
            '--work-tree',
        )
        index += 2 if has_value else 1
    return index
