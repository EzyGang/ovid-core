# Control permissions

A permission policy decides for each tool call of an agent: the call runs, the user answers it, or it is denied.
Ovid Core has the decisions. Your application selects the rules, stores the answers and shows the questions.

## What is not a security boundary

A policy prevents accidents and shows the user what an agent wants to do.
It does not stop a model or a person that wants to avoid it.
A policy decides over the call that the tools describe, and these things stay hidden:

- A script file, `python3 -c`, `make` or `ssh` can run a command that the text of the call does not show.
- A program or an expansion can make a path at run time. No restricted folder and no path rule sees it.
- A restricted folder sees a command for a folder around it only for the common programs, such as `grep -r`, `git grep`, `rg`, `find`, `cp -r`, `tar`, `ls -R`, `rm -r`, `mv`, `chmod -R` and `chown -R`.
- A tool can describe its calls in a wrong way. The policy believes each tool of the application and of its plugins.
- A file can become a symbolic link between the check and the call.

The tools run with all permissions of the process.
Use a container, a virtual machine or another user account when you need a boundary.

## Give an agent a policy

`AgentDefinition.permissions` takes one `PermissionPolicy`:

```python title="notes_agent.py"
from pathlib import Path

from ovid_core import AgentDefinition, BaseModel
from ovid_core.permissions import PermissionPolicy, PermissionRule
from ovid_core.routing import ModelRef
from ovid_core.tools import BaseTool, CallAccess, PathAccess, ToolExecutionContext, ToolResult


class NoteArguments(BaseModel):
    path: str
    text: str


class WriteNoteTool(BaseTool[None, NoteArguments, ToolResult]):
    id = 'write_note'
    description = 'Write a note.'
    args_type = NoteArguments
    result_type = ToolResult

    async def describe_access(self, context: ToolExecutionContext[None], arguments: NoteArguments) -> CallAccess:
        return CallAccess(complete=True, paths=(PathAccess(path=arguments.path, kind='write'),))

    async def execute(self, context: ToolExecutionContext[None], arguments: NoteArguments) -> ToolResult:
        return ToolResult(content=f'Wrote {arguments.path}.')


def build_definition(root: Path, *, refusal: str | None = None) -> AgentDefinition[None, str]:
    policy = PermissionPolicy(
        workspace=root,
        mode='ask',
        rules=(
            PermissionRule(path='drafts/**', verdict='allow'),
            PermissionRule(path='*.lock', verdict='deny'),
        ),
        restricted_folders=('~/.ssh', 'secret'),
        refusal=refusal,
    )
    return AgentDefinition(
        model=ModelRef(name='main'),
        deps_type=type(None),
        output_type=str,
        tools=(WriteNoteTool(),),
        permissions=policy,
    )
```

A call that needs an answer ends the run with a `DeferredRunResult`, as [Deferred runs](../api/agents.md#deferred-runs) describes.
Show its requests, and continue the run with the answers.
The policy also applies to the calls of a `run_code` script. A script cannot wait for the user, so the call fails with an error that the script can catch.

A child agent has a definition of its own. Give it a policy too.
The two agents can share one policy object, and then the answers of the user apply to both.

### Test the policy

`ScriptedModel` makes the calls, and the result shows the decisions:

```python title="test_notes_agent.py"
from pathlib import Path

from notes_agent import build_definition
from ovid_core.agents import AgentFactory
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import ToolReturnPart
from ovid_core.runtime import DeferredRunResult
from ovid_core.testing import ScriptedModel


async def test_a_rule_allows_the_drafts_and_the_user_answers_the_other_notes(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ('write_note', {'path': 'drafts/a.md', 'text': 'x'}, 'draft'),
            ('write_note', {'path': 'uv.lock', 'text': 'x'}, 'lock'),
            ('write_note', {'path': 'plan.md', 'text': 'x'}, 'plan'),
        ]
    )
    factory = AgentFactory(
        config=OvidConfig(models={'main': ModelConfig(provider='test', model='scripted')}), model_factory=model
    )
    agent = await factory.build(build_definition(tmp_path))

    result = await agent.run('Write the notes.', deps=None)

    assert isinstance(result, DeferredRunResult)
    assert [call.tool_call_id for call in result.requests.calls] == ['plan']
    returned = [part for message in result.messages for part in message.parts if isinstance(part, ToolReturnPart)]
    assert {part.tool_call_id: part.outcome for part in returned} == {'draft': 'success', 'lock': 'denied'}
```

## The order of the decisions

The policy decides after each `handle_before_tool` hook, so it sees the arguments that the tool gets.
The first step that answers wins:

1. An entry of the `blocklist` denies the call.
2. A `deny` rule denies the call.
3. An approval of the user for exactly this call lets it run.
4. A restricted folder asks, also when a rule, a grant or the mode allows the call. A command that nobody can read also asks here when a `deny` rule can cover it. A command with an unknown value that can match a blocklist entry asks too.
5. A question of a hook or of the tool itself, or an `ask` rule, asks.
6. An `allow` rule or a stored grant lets the call run.
7. The mode lets the call run.
8. An answer for the session lets the call run. It also answers the question of step 5 that a hook or the tool asks.
9. The user answers the call.

A failure of the check denies the call.

### Modes

| `mode` | What still asks |
| --- | --- |
| `yolo` | Nothing. The `ask` rules do not apply, and the steps 1, 2 and 4 and the question of a hook or of a tool still do. |
| `write` | Commands, changes outside the workspace, calls that their tool does not describe, and MCP tools |
| `ask` | Also changes in the workspace, and resources such as a web page |
| `always_ask` | The same as `ask`. The policy uses no stored grant and no answer for the session. |

A tool with `ToolApproval(required=True)` asks when neither a rule nor the mode allows its call.

### Rules

`PermissionRule` has these fields. In one command or one path, the first rule that matches decides.

| Field | Meaning |
| --- | --- |
| `tool` | The name of a tool that the model sees. `None` covers each tool. |
| `match` | A pattern for one command, for example `git status*`. `*` matches each text. |
| `path` | A pattern for a file that the call reads or writes. A relative pattern covers only paths in the workspace. For a command, it covers the folder where the command runs. |
| `verdict` | `allow`, `ask` or `deny` |

- A call with several commands or paths needs an `allow` for each of them.
- A `deny` or `ask` rule ignores letter case. An `allow` rule keeps it.
- A `deny` or `ask` rule also sees the command behind `sudo` or in `bash -c`. An `allow` rule covers only a command whose program is certain.
- A `cd` or a `pushd` changes the folder of the commands after it, for a rule with a `path` and for a grant. When nobody knows the folder, for example after `cd "$DIR"`, no such `allow` rule and no grant covers the command, and such a `deny` rule asks.
- An `allow` rule with a `path` covers a command after `cd` only when the folder exists. A `cd` that fails leaves the next command in the folder before it.
- A `deny` or `ask` rule and a pattern of the blocklist compare more than the written text. They see `/bin/rm x` and `rm.exe x` as `rm x`. They also ignore the options before the subcommand of `git`, so `git push*` matches `git -C lib push`. An `allow` rule compares only the written text.
- Other programs also have options before a subcommand, for example `docker --context x push`. Write `docker*push*` to match such a command.
- An `allow` rule with only a `path` covers files and no command. A command in that folder can also change files in other places. Add `tool` or `match` to allow the commands in a folder.
- A search asks when a file of a `deny` or `ask` rule can be in its folder.
- A rule that nobody can check, because the tool does not describe the call, asks.

`rule_names` gives a tool the rules of another tool, for example `{'shell_start': 'shell'}`.

### Runs without a user

Set `refusal` when no user can answer, for example in a scheduled job.
Each question then becomes a denial with this text, and the model continues.

## Bind an approval to the call

An approval covers only the arguments that the request showed.
When a hook changes the arguments after the approval, the call asks again with the new arguments.
A run with a `refusal` denies the call.
This also applies to an agent without a policy, to the calls of a child agent, and to a hook that changes the call on each start.

A request shows the arguments that the tool would get, so it can differ from the call of the model.

## Declare what a tool reaches

A tool describes its calls with a `CallAccess`.
The default is unknown: the call asks in each mode except `yolo`, and a restricted folder checks each text in its arguments.

Set `access` when each call reaches the same things:

```python
from ovid_core.tools import BaseTool, CallAccess


class ClockTool(BaseTool[None, ClockArguments, ToolResult]):
    access = CallAccess(complete=True)
```

`complete=True` tells that the lists name everything, so a complete access without entries declares a harmless call.
Override `describe_access` when the access depends on the arguments, as `WriteNoteTool` does.
The method runs before each start of the tool, so it must change nothing.

| Entry | Use |
| --- | --- |
| `PathAccess(path, kind)` | A file or a folder. `kind` is `read`, `write` or `search`. A relative path starts at the workspace root. |
| `CommandAccess(folder, reading, paths, searched)` | A shell command. [`describe_shell_call`](../native/shell.md#read-a-command-for-your-own-rule) of Ovid Native builds it. |
| `ResourceAccess(scheme, url, asks)` | A resource with a URL. `asks=True` wants a question outside `yolo` and `write`. |

- Declare `complete=True` only when you know all effects. The policy cannot find a wrong declaration.
- Leave `complete` out when you know only a part. The policy checks this part and still handles the call as unknown.
- `ToolEffect` does not replace the access. It tells whether a call can run again, and it names no path.

A tool from a Pydantic AI capability declares its access in `metadata`, for example `{'ovid_access': {'complete': True}}`.
A scheme handler with the `file` backing names its paths with the method `describe_access(url)` of `AccessDescriber`.

An MCP server writes the names and the hints of its tools, so the policy reads none of them.
Name the servers that need no question in `trusted_servers`. A restricted folder still asks.

## Block commands

`CommandBlocklist` holds the commands that never run, in each mode and after an approval:

```python
from ovid_core.permissions import BlockedCommand, CommandBlocklist

blocklist = CommandBlocklist(
    entries={
        'shutdown': BlockedCommand('stops the computer', lambda command: command.program == 'shutdown'),
    },
    patterns=('git push*--force*',),
)
```

`matches` gets each command that the text can run, also behind a launcher such as `sudo`.
A text that the reader cannot follow is blocked too.

`unknown_values` lists the values to try for a variable or a substitution whose value nobody knows, for example `/`:

- No rule and no grant allows a command when an entry or a pattern matches with one of them.
- When a complete argument is unknown and an entry matches, the command asks in each mode. `rm -rf "$DIR"` asks, and `rm -rf "$DIR/build"` does not. `rm -rf "$DIR/"` and `rm -rf "$DIR"/*` ask too, because an empty value makes them delete the root.
- Set `asks_for_unknown=False` in a `BlockedCommand` that would ask for normal commands, for example an entry for `kill -1`.
Ovid Core has no entries of its own.

## Keep the answers of the user

`SessionAnswers` keeps the "always in this session" answers in memory.
Call `remember(conversation_id, request)`, and then approve the request.
One answer covers one tool in one conversation. For a web page it covers only the scheme, and for an MCP tool only its server.
A foreground child agent follows the answers of the conversation of its parent.

A grant is an "always allow" answer that you store.
A request that can get one has it in `metadata['grant']`, as a `GrantOffer` with the `tool` and its `subjects`.
A subject is an exact command, or a workspace folder in which the tool can change files.
Show the subjects to the user, store them, and return them from your `GrantStore`:

```python
from ovid_core.permissions import GrantOffer, Grants


class FileGrants:
    """The grants of one workspace. A subject names no workspace, so keep the grants of each one apart."""

    async def load(self) -> Grants:
        return frozenset(self.rows)

    async def add(self, offer: GrantOffer) -> None:
        self.rows |= {(offer.tool, subject) for subject in offer.subjects}
```

A request has these other keys in `metadata`:

| Key | Meaning |
| --- | --- |
| `restricted_folder` | The folder that the call reaches. No grant and no answer for the session covers such a call. |
| `mcp_server` | The ID of the MCP server of the tool |
| `scheme`, `url` | The resource that the call reads |
