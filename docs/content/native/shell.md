# Shell tools and background commands

`ovid_native.shell` lets a model run commands in the workspace.
Installation adds no tool to an agent. Add each capability explicitly.

| Module | Contents |
| --- | --- |
| `ovid_native.shell.capability` | `ShellCapability` adds the tool `shell`, which runs one command and waits for its end |
| `ovid_native.shell.jobs` | `ShellJobs`, the service that keeps the background commands of all conversations |
| `ovid_native.shell.jobs_capability` | `ShellJobsCapability` adds the tools `shell_start`, `shell_status`, `shell_output` and `shell_cancel` |
| `ovid_native.shell.job_commands` | `build_shell_job_commands`, the commands of a server for its client |
| `ovid_native.shell.access` | `describe_shell_call`, which tells a permission policy what a command reaches |
| `ovid_native.shell.calls` | `format_shell_stub`, which describes a call in one line for a context pruning |
| `ovid_native.shell.models` | The limits, the environment and the names that you can change |
| `ovid_native.command.reading` | `read_command`, which reads a command text |

## What is safe and what is not

These tools run commands with all permissions of your user account.
They are not a sandbox, and no option of them is a security boundary.

The tools do these things for you:

- The tools `shell` and `shell_start` ask for approval, until you pass another `approval`.
- A command does not get the API keys of the model providers. `ShellEnvironment.removed` lists the variables.
- The redactor of the agent removes known secrets from the output, the saved output, the events and the reports. This includes a secret at a cut or between two reads.
- A cancelled or failed call of `shell` deletes its saved output.
- A command has a time limit, and its output has a size limit.
- The end of a command stops its processes. The close of `ShellJobs` stops each background command.

The tools do not do these things:

- They do not limit the files, the network or the programs that a command can use.
- They do not remove a secret that the redactor does not know, or that a command encodes, for example with `base64`.
- They do not stop a process that leaves the process group of its command, for example with `setsid`.

A rule that reads the command text prevents accidents. It does not stop a model or a person that wants to avoid it:

- A script file, `python3 -c`, `make` and `ssh` can run a command that the text does not show.
- A variable can hold a program or a path that only the run knows.

Use a container, a virtual machine or another user account when you need a boundary.

## Add the tools to an agent

This example gives an agent the two capabilities and serves it on stdio:

```python
from pathlib import Path

from ovid_core.agents import AgentDefinition, AgentFactory
from ovid_core.routing import ModelRef
from ovid_core.server import AgentRegistration, ServerEventHub, allow_parent_process, create_stdio_server
from ovid_core.services import AgentServices
from ovid_native.shell.capability import ShellCapability
from ovid_native.shell.job_commands import build_shell_job_commands
from ovid_native.shell.jobs import ShellJobs
from ovid_native.shell.jobs_capability import ShellJobsCapability
from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding


async def serve(factory: AgentFactory, root: Path) -> None:
    events = ServerEventHub()
    async with (
        NativeWorkspaceSession(root=root) as workspace,
        ShellJobs(workspace=workspace, publish=events.publish) as jobs,
    ):
        agent = await factory.build(
            AgentDefinition[None, str](
                model=ModelRef(name='main'),
                deps_type=type(None),
                output_type=str,
                capabilities=(ShellCapability(), ShellJobsCapability(jobs=jobs)),
                services=AgentServices((create_workspace_binding(workspace),)),
            )
        )
        server = create_stdio_server(
            agents=(AgentRegistration(id='main', description='Runs commands', agent=agent),),
            commands=build_shell_job_commands(jobs),
            authorize=allow_parent_process,
            events=events,
            report_sources=(jobs,),
        )
        await server.run()
```

An agent without a server uses the same capabilities. It gets no report when a background command ends.

Configuration cannot add these capabilities, because a configuration file must not turn off an approval.

## Configure the shell tool

`ShellCapability` has these arguments:

| Argument | Default | Meaning |
| --- | --- | --- |
| `approval` | required, `Run a shell command` | The approval of each call |
| `artifacts` | none | An `ArtifactStore` that saves a long output in full |
| `saved_notice` | an address and a `read` call | The text that tells the model how to read a saved output. `{address}` becomes the address. |
| `environment` | `ShellEnvironment()` | The variables that each command gets, and the variables that no command gets |
| `limits` | `ShellLimits()` | The output limits and the time limits |
| `workspace` | `default` | The name of the workspace binding |
| `wire_names`, `descriptions` | none | Another name or description. The key of the tool is `run`. |
| `instructions` | the use of the tool | Instructions for the model |

`ShellLimits` has these fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `output` | 64 KiB, the first 16 KiB | The output that the model gets |
| `saved_output` | 24 KiB, the first 8 KiB | The output that the model gets when `artifacts` is set |
| `script_output` | 1 MiB, the first 256 KiB | The output that a `run_code` script gets |
| `default_timeout_seconds` | 300 | The time limit of a call without `timeout_seconds` |
| `max_timeout_seconds` | 3600 | The highest `timeout_seconds` of a call. It also limits the default. |

An output over its limit keeps its start and its end around a marker line.
Give an artifact store only to an agent that can read `artifact://` addresses, for example with [`ArtifactSchemeHandler`](../api/extensions.md).

The default variables keep a program from waiting for a user. For example, `PAGER` is `cat` and `GIT_TERMINAL_PROMPT` is `0`.
The `env` argument of a call comes last, so a call can set each variable. The approval of the call shows it.

### Results

The result of a call is a text with the output and the exit code.
A command that fails gives a successful tool result with its exit code, so the model can read the error.
A script gets the fields of `ShellScriptResult` instead of a text.

The metadata of a result has these keys:

- `exit_code`, `timed_out`, `omitted_bytes` and `wall_time_ms` describe the run. A script call has these facts in its content.
- `artifact` is the address of the saved output.
- `changed_paths` lists the files that a redirect such as `> out.txt` changed.

The text of a command does not show the other files that it changes.
For these files, the session publishes an `invalidate` event, as [Report workspace changes](command.md#report-workspace-changes) describes.

## Configure the background commands

Create one `ShellJobs` service for the life of the process, and give it to each agent that can start commands:

| Argument | Default | Meaning |
| --- | --- | --- |
| `workspace` | required | The session that runs the commands. Its close kills them. |
| `artifacts` | none | An `ArtifactStore` that saves the output of each ended command |
| `publish` | none | A function that gets the events, for example `ServerEventHub.publish` |
| `names` | `ShellJobNames()` | The names of the tools, the events and the limit |
| `max_jobs` | 4 | The highest number of running commands in one conversation. A session runs at most 8. |
| `max_ended_jobs` | 64 | The number of ended commands that the service remembers for all conversations |
| `report_chars` | 2000 | The length of the output in a report |

`ShellJobsCapability` takes `jobs`, and the arguments `approval`, `environment`, `descriptions`, `instructions` and `workspace` of the shell tool.
`limit` is the output limit of one read. `max_wait_seconds` limits the wait of one read.
The names of the tools come from `ShellJobs.names`, so the errors and the events use the same names.

An agent can also use a session of its own.
Do this when the application builds its agents again, because the close of an agent session must not stop the commands.
The capability connects the two sessions with `follow_changes`, so the agent sees the file changes of a command when it ends.

### Reports and events

`ShellJobs` is a report source. Pass it to `report_sources`, and the conversation gets a report when a command ends.
The model does not have to ask for the state.
A cancelled command gives a short report without output.

The service publishes these events as `CapabilityEvent` values:

| Event | Payload |
| --- | --- |
| `shell_job.started` | `job_id`, `command`, `pty` |
| `shell_job.finished` | `job_id`, `command`, `state`, `exit_code`, `duration_ms` |
| `shell_job.report_queued` | `job_id`. A run with `continue_pending` gives the report to the model. |

### Commands for a client

`build_shell_job_commands(jobs, prefix='shell-jobs')` needs no extra of Ovid Core.
Pass `None` for `jobs` in a server without background commands, so its client can send the same commands.

| Command ID | Arguments | Result |
| --- | --- | --- |
| `shell-jobs-list` | `conversation_id` | `jobs`, each with its command, its state and its elapsed time |
| `shell-jobs-cancel` | `conversation_id`, and `id` or `all: true` | `cancelled`, the number of stopped commands |
| `shell-jobs-wait` | `conversation_id`, `timeout_seconds` | `ended`, `running` and `queued_reports` |

`shell-jobs-wait` waits for each command at most its own `wait_seconds`. A client without a user calls it before it ends.
The wait can be longer than `ServerConfig.request_timeout_seconds`. Its own arguments limit it.

### End of the server

A background command never survives its server.
Open the session and the service in one `async with` statement, as the example above does. The service then closes first.
Without such a block, call `await jobs.aclose()` first, and then `await workspace.close()`.
`aclose` refuses new commands, stops all commands and sends no report.
When the process ends without this call, [Reap orphaned processes](command.md#reap-orphaned-processes) describes how the next process stops the commands.

## Connect approvals

The tools `shell` and `shell_start` declare an approval, so each call waits for the answer of the user.
`AgentDefinition.tool_approval` replaces the approval of all tools of an agent.

Give the agent a [permission policy](../guides/control-permissions.md) for approval modes and for rules about the commands.
This policy denies `git push`, allows `git status` and asks for each other command:

```python
from ovid_core.permissions import PermissionPolicy, PermissionRule

policy = PermissionPolicy(
    workspace=root,
    mode='write',
    rules=(
        PermissionRule(tool='shell', match='git push*', verdict='deny'),
        PermissionRule(tool='shell', match='git status*', verdict='allow'),
    ),
    rule_names={'shell_start': 'shell'},
)
```

Give the policy to `AgentDefinition.permissions`. It then applies in each of these places:

- to the calls of the model
- to the calls of a `run_code` script
- to the calls after an approval of the user

A child agent has a definition of its own. Give the policy to it too.
The rules compare the name that the model sees, so change them when you change a wire name.

## Read a command for your own rule

`read_command(text)` reads a text, and it returns a `CommandReading` of `ovid_core.tools.commands`.
It runs nothing. It blocks its thread, so call it with `asyncio.to_thread`.
`variables` takes the known values of environment variables, for example `read_command(text, variables={'OUT': '/srv/out'})`.
`await describe_shell_call(arguments)` from `ovid_native.shell.access` reads the arguments of a call in a worker thread.
It returns the `CallAccess` that the shell tools give to a permission policy. Use it in a shell tool of your own.
`CommandAccess.paths` in it lists each path that a word or a redirect of the command shows, also after `@`, `=` or `:`.
`CommandAccess.searched` lists each folder that a program such as `grep -r`, `rg`, `find`, `cp -r`, `tar`, `ls -R`, `rm -r`, `mv` or `chmod -R` reads or changes with everything in it.

A denial and an approval need opposite answers, so a reading has two lists:

| Field | Use | Content |
| --- | --- | --- |
| `possible` | deny or ask | Each command that the text can run, also when it is not sure. `None` when the reader cannot follow the text. |
| `certain` | allow | All commands of the text. Empty when the text does not show for sure what runs. |

```python
from ovid_native.command.reading import read_command

reading = read_command('sudo -u root git push && echo "$NAME" > log')
print([(item.program, item.arguments) for item in reading.possible or ()])
# [('', ()), ('sudo', ('-u', 'root', 'git', 'push')), ('git', ('push',)), ('echo', ('$NAME', '>', 'log'))]
print(reading.certain)
# ()
```

### Commands to deny

`possible` contains more commands than the shell runs. It finds a command in these places:

- after a launcher such as `sudo`, `env`, `xargs`, `timeout`, `nohup` or `wsl`, and after an option that the reader does not know
- in the text of `bash -c`, `eval`, `trap`, `su -c`, `powershell` or `cmd /c`, to a depth of three
- with each value that the text or `variables` gives a variable, for example `rm -rf /` in `T=/; rm -rf "$T"`
- in a substitution, a function, a loop or a here-document of a shell
- in the commands of `find`, with the search folders as arguments
- after `cd`, with the folder before each relative argument
- in each part of a text that the shell rejects

Each `PossibleCommand` has these fields:

- `program` is the name without its folder, in lower case. It is empty for the entry of a complete text.
- `arguments` holds the arguments after quote removal, then each redirect as its operator and its target.
- `texts` holds the command as written and from its program on, for a pattern.
- `words` holds the words as `ShellWord` values with their expansions.
- `redirects` holds the files that the command opens.
- `has_input` tells that a pipe or a here-text gives the command its input.
- `folder` is the folder where the command runs, relative to the folder of the call. It changes after `cd` and `pushd`, and a change in a subshell ends with the subshell. `None` means that the text does not show the folder.

A variable keeps its name in a word when nobody knows its value, or when it has more than 16 values.
`describe_shell_call` knows the `env` argument of the call and each variable of the process that holds an absolute path.

`possible` is `None` for a text that is nested too deeply or can start too many programs. `incomplete_reason` tells why.
The shell can still run such a text. Deny it or ask the user.

### Commands to allow

`certain` is empty in each of these conditions, among others:

- The text has a redirect, an assignment, a substitution that can hide a command, or a compound command.
- A program such as `sudo`, `xargs` or `bash -c` runs another command.
- The program name comes from a variable.
- The call sets variables with `env`, because a variable such as `PATH` can change each program.

An argument of a `CertainCommand` can still have an expansion, for example `ls *.py`:

- `exact_text` is the only text that the command can have, or `None` with an expansion. Compare it with a stored answer of the user.
- `text` has a NUL character for each unknown word, so only a wildcard of a pattern covers it.
- `folder` is the same as in a `PossibleCommand`.
- `known_parts` holds the text around the unknown words. An unknown word can become an option that a deny rule must see.

Allow a call only when `certain` is not empty and each command in it is allowed.

A job with `pty: true` runs in the shell of the system and not in the embedded shell.
Pass `platform_shell=True` to both functions for such a text.
On Windows, this shell is `cmd.exe`. The reader finds the parts of its text, and it does not know the rules of `cmd.exe`.
