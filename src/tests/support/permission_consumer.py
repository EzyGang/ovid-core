import shlex
from itertools import zip_longest

from pydantic import JsonValue

from ovid_core.hooks import Deny, RequireApproval, ToolCall, ToolCallSource
from ovid_core.permissions import PermissionRequest
from ovid_core.runtime import ConversationId
from ovid_core.tools import CallAccess, CommandAccess, PathAccess, ToolApproval, ToolExecutionContext
from ovid_core.tools.commands import CertainCommand, CommandReading, PossibleCommand, ShellWord, get_program
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import RecordingTool, ValueArguments


CONVERSATION = ConversationId.new()
HARMLESS = CallAccess(complete=True)
UNKNOWN = CallAccess()


def read_words(text: str) -> tuple[ShellWord, ...]:
    kinds = {'$': 'value', '*': 'pattern'}
    return tuple(
        ShellWord(text=word, expansion=next((kind for sign, kind in kinds.items() if sign in word), 'none'))
        for word in shlex.split(text)
    )


def run_command(
    text: str,
    *,
    folder: str = '.',
    folders: tuple[str | None, ...] = (),
    paths: tuple[str, ...] = (),
    searched: tuple[str, ...] = (),
) -> CallAccess:
    """Return the access of a command. In `text`, `&&` separates commands, and `sudo` makes a command uncertain.

    `folders` holds the folder of each command, for a reader that tells it.
    """
    parts = [read_words(part) for part in text.split('&&')]
    places = tuple(zip_longest(parts, folders))
    possible = tuple(
        PossibleCommand(
            texts=(' '.join(word.text for word in words),),
            program=get_program(words[0].text),
            arguments=tuple(word.text for word in words[1:]),
            words=words,
            folder=place,
        )
        for words, place in places
    )
    is_certain = not any(words[0].text == 'sudo' for words in parts)
    certain = tuple(CertainCommand(words=words, folder=place) for words, place in places) if is_certain else ()
    reading = CommandReading(possible=possible, certain=certain)
    command = CommandAccess(folder=folder, reading=reading, paths=paths, searched=searched)
    return CallAccess(complete=True, commands=(command,))


def write_files(*paths: str) -> CallAccess:
    return CallAccess(complete=True, paths=tuple(PathAccess(path=path, kind='write') for path in paths))


def read_files(*paths: str) -> CallAccess:
    return CallAccess(complete=True, paths=tuple(PathAccess(path=path, kind='read') for path in paths))


def search_folders(*paths: str) -> CallAccess:
    return CallAccess(complete=True, paths=tuple(PathAccess(path=path, kind='search') for path in paths))


def build_request(
    access: CallAccess,
    *,
    tool: str = 'tool',
    arguments: dict[str, JsonValue] | None = None,
    source: ToolCallSource = 'ovid',
    capability_id: str | None = None,
    approval: ToolApproval = ToolApproval(),
    question: RequireApproval | None = None,
    is_approved: bool = False,
) -> PermissionRequest:
    call = ToolCall(
        tool_name=tool, tool_call_id='call', arguments=arguments or {}, source=source, capability_id=capability_id
    )
    return PermissionRequest(
        call=call,
        access=access,
        conversation_id=CONVERSATION,
        approval=approval,
        question=question,
        is_approved=is_approved,
    )


def describe(decision: Deny | RequireApproval | None) -> str:
    if decision is None:
        return 'run'
    return 'deny' if isinstance(decision, Deny) else 'ask'


class DescribedTool(RecordingTool):
    """Run a command that `access` describes, or fail when it is an error."""

    id = 'described'

    def __init__(self, access: CallAccess | Exception) -> None:
        super().__init__()
        self._described = access

    async def describe_access(
        self, context: ToolExecutionContext[AgentDependencies], arguments: ValueArguments
    ) -> CallAccess:
        del context, arguments
        if isinstance(self._described, Exception):
            raise self._described
        return self._described
