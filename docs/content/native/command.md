# Workspace commands and jobs

`ovid_native.command` runs shell commands from the workspace root. A foreground command returns one bounded result. A command job runs in the background, and the application reads its output while the job runs.

The command domain is trusted host execution. A command can read and change paths outside the workspace. It is not a sandbox. The application owns the approval policy, the environment defaults for programs without a user, and the presentation of a result.

This page describes the calls of an application. [Shell tools and background commands](shell.md) describes the tools for a model.

## Run a foreground command

`NativeWorkspaceSession.command` runs a command through an embedded Bash-compatible shell. The command reads from a null input.

```python
from pathlib import Path

from ovid_native.command.models import WorkspaceCommandRequest
from ovid_native.workspace.service import NativeWorkspaceSession


async def build(root: Path) -> None:
    session = NativeWorkspaceSession(root=root)
    try:
        result = await session.command.execute(
            WorkspaceCommandRequest(command='cargo build', timeout_seconds=600, max_head_bytes=4_096)
        )
        print(result.exit_code, result.tail)
    finally:
        await session.close()
```

A request has these limits:

- `cwd` must resolve to an existing directory. The directory can be outside the workspace root.
- `env` and `env_remove` change the environment. See [Set the environment](#set-the-environment).
- `timeout_seconds` is between 1 and 3600 seconds.
- `max_output_bytes` limits the output that the result keeps.
- `owner_tag` is an optional opaque text of 1 to 128 characters. The process records keep it. See [Reap orphaned processes](#reap-orphaned-processes).
- `artifact_path` is an optional path of a new file for the full output.
- `max_artifact_bytes` limits that file. It is between 1 byte and 1 GiB, with a default of 64 MiB.

The result keeps the first `max_head_bytes` as `head` and the last bytes as `tail`. `omitted_bytes` counts the bytes between them. A cut never splits a UTF-8 character. `workspace_revision` holds the workspace revision after the run. See [Report workspace changes](#report-workspace-changes).

With `artifact_path`, the runner writes the full merged output to the file only when the output exceeds `max_output_bytes`. It writes the bytes that it kept in memory first, then streams the rest. The file has mode `0o600` on Unix. A byte after `max_artifact_bytes` does not go into the file.

- `artifact_bytes` counts the bytes in the file. It is 0 when the runner wrote no file.
- `artifact_dropped_bytes` counts the bytes after the file limit.
- `head`, `tail`, and `omitted_bytes` do not change.

When the runner cannot create or write the file, it stops writing the file and the command runs to its end. A file that already exists at `artifact_path` causes this error too. The result keeps `head`, `tail`, `omitted_bytes`, and `exit_code`.

- `artifact_error` gives the reason, for example `cannot write the command output file: File exists (os error 17)`. The reason contains no path and no output. It is `None` when the file has no error.
- `artifact_bytes` counts the bytes that the runner wrote before the error.

A cancelled call has no result, but the file can exist. The runner writes nothing to it after the call ends, so the application can delete it.

Each command owns a process scope. The scope is a Job Object on Windows and one process group on Unix. When the command completes, times out, or is cancelled, Ovid Native stops every process in the scope. A later session can stop the processes that a lost host left. See [Reap orphaned processes](#reap-orphaned-processes).

The command returns when its shell ends and its output closes. A process outside the scope can keep the output open, for example a server that a `nohup` command starts in its own session. So the command returns at most 250 ms after the shell ends, or after the timeout or the cancellation stops the scope.

- `output_open` is `True` when a process still held the output at the return. The result then does not contain the output that the process writes later.
- `output_open` is `False` when the output closed before the return.

Commands run at the same time, in one session or in different sessions.

### Set the environment

Commands and jobs inherit the environment of the host process.

- `env` adds variables, or replaces inherited ones.
- `env_remove` names the variables that the command does not inherit. On Windows, the names compare without case.
- A name in `env` and in `env_remove` gets the value of `env`.

### Limits of the process scope

The end of a scope stops only its own processes. Other processes of the host continue to run. The scope does not contain these parts of a command:

- On Unix, a process that calls `setsid` or `setpgid` leaves the scope.
- On Windows, a process that another service starts is outside the scope. Examples are a process from WMI or from the Task Scheduler.
- A builtin of the shell runs inside the host process, so the scope cannot stop it.

### Recursion

A command that recurses without an end stops with an error such as `f: recursion too deep`. This applies to a function, to `eval`, and to a trap.

- A simple function can call itself 1,000 times. The variable `FUNCNEST` sets a lower limit.
- A command runs at most 256 shell tasks at the same time. Each level of a recursion in a pipeline or in `$(...)` needs one more task, so such a recursion stops earlier.

## Start a command job

`NativeWorkspaceSession.command_jobs` starts and controls command jobs. The `WorkspaceOperation.COMMAND_JOBS` operation enables it. Native sessions enable the operation by default.

```python
from ovid_native.command.models import WorkspaceCommandJobRequest

jobs = session.command_jobs
started = await jobs.start(WorkspaceCommandJobRequest(command='python -m http.server 8000'))
```

`start` returns a `WorkspaceCommandJobSnapshot`. Use its `job_id` in each later call. A job has these request fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `command` | required | The command text |
| `cwd` | workspace root | An existing directory, inside or outside the workspace root |
| `env` | empty | Variables that replace or add to the host environment |
| `env_remove` | empty | Variables of the host environment that the job does not inherit |
| `timeout_seconds` | `None` | Stops the job after 1 to 86400 seconds. `None` sets no limit |
| `pty` | `False` | Runs the job on a pseudoterminal |
| `cols`, `rows` | 120, 40 | The terminal size for a PTY job |
| `max_buffer_bytes` | 1 MiB | The output that the job keeps, from 64 KiB to 8 MiB |
| `owner_tag` | `None` | An opaque text of 1 to 128 characters that the process records keep |

A cancellation of `start` stops the new job, because no caller has its ID.

A job without a PTY reads its input from a pipe. Send input with `write`. The job keeps its process scope after its command ends. Processes that the command starts in the background continue to run until the job stops.

## Read job output

`poll(job_id, offset=0, strip_ansi=False)` returns the output from `offset` to the end. Pass the `next_offset` of the previous snapshot to get only new output.

```python
snapshot = await jobs.poll(started.job_id)
offset = snapshot.next_offset
snapshot = await jobs.poll(started.job_id, offset=offset)
```

The job merges standard output and standard error. Offsets count every byte that the job printed, so they only grow. The job keeps the first 64 KiB as the head and a rolling tail. When the buffer is full, the job drops the oldest tail bytes. With a buffer under 128 KiB, the head and the tail each get half of it.

A snapshot has these output fields:

- `head` holds the requested bytes that are in the head.
- `tail` holds the requested bytes that the rolling tail still keeps.
- `omitted_bytes` counts the requested bytes that the job dropped.
- `truncated_before` counts every byte that the job dropped.
- `next_offset` is the offset for the next poll.

While the job prints, a poll stops before an incomplete UTF-8 character. The next poll returns the whole character. `strip_ansi=True` removes ANSI escape sequences from the returned text. The job keeps the original bytes.

## Control a job

| Method | Result |
| --- | --- |
| `write(job_id, data)` | Sends text to the job input |
| `resize(job_id, cols=..., rows=...)` | Changes the terminal size of a PTY job |
| `signal(job_id, 'interrupt')` | Sends Ctrl+C to a PTY job |
| `signal(job_id, 'terminate')` | Stops every process of the job after a grace period of 500 ms on Unix |
| `signal(job_id, 'kill')` | Stops every process of the job at once |
| `wait(job_id, timeout_seconds=...)` | Waits for the job to stop and returns a snapshot |
| `list()` | Returns a snapshot of each job without output |

`wait` returns when the job stops and its output closes. Background processes can keep the output open, so `wait` returns at most 250 ms after the job stops. It also returns when `timeout_seconds` ends.

The snapshot `status` is one of these values:

- `running`: the command still runs.
- `exited`: the command ended with `exit_code`.
- `failed`: the shell could not run the command. The output holds the reason.
- `timed_out`: the job reached `timeout_seconds`.
- `killed`: a `terminate` or `kill` signal stopped the job.

## Read what a command runs

`parse_command` returns what a command text runs, and runs nothing. An application can check the result before it approves a command.

```python
from ovid_native.command.parse import parse_command

parsed = parse_command('cat "$HOME/x" && echo $(date) > out.txt')
print([[word.text for word in command.words] for command in parsed.commands])
# [['cat', '$HOME/x'], ['echo', '$(date)'], ['date']]
```

The function uses the parser and the parser options of the embedded shell. It does not describe the platform shell of a job with `pty=True`. The call needs no session. It blocks its thread, so an async application calls it in a worker thread.

A `ParsedCommand` has these fields:

- `commands` holds each simple command in source order. It includes the commands in a compound command, a function body, or a substitution at any depth.
- `compounds` holds the kind and the redirections of each compound command and function definition.
- `rejected_texts` holds the text of each command substitution that the parser rejects. The shell can still run the other commands.

Each `SimpleCommand` has these fields:

- `words` holds the program and its arguments after quote removal.
- `assignments` holds the variable assignments before the program.
- `redirects` holds the files that the redirections open.
- `here_texts` holds the texts of here-documents and here-strings.

`ShellWord.expansion` tells what the shell expands in a word:

| Value | Meaning | Examples |
| --- | --- | --- |
| `none` | The program gets `text`, with no change | `'a b'` |
| `pattern` | A glob, a tilde, or braces | `*.py`, `~/x`, `{a,b}` |
| `value` | The value of a parameter, a number, or the output of commands in `commands` | `$name`, `$((1 + 2))`, `$(date)` |
| `other` | An expansion that can run or change something that the result does not show, or a process substitution | `${name@P}`, `${!name}`, `<(date)` |

A word with more than one expansion has the value that is last in the table. With an expansion, `text` keeps the source of the expansion. The shell can then pass another text, no word, or many words. `is_known` is `True` only for `none`.

`parse_command` raises these errors:

- `CommandSyntaxError` means that the shell rejects the text.
- `CommandParseLimitError` means that the text is too long or nested too deeply. The shell can still run such a text, for example subshells with more than 300 levels.

The result does not show a command that only the run can show. Examples are the value of a variable that `eval` runs, or the content of a script file.

`parse_command` does not know what a program does with its arguments, for example `sudo` or `bash -c`. An application that denies or approves commands uses `read_command`. See [Read a command for your own rule](shell.md#read-a-command-for-your-own-rule).

## Report workspace changes

A command can write files, but Ovid Native does not know which files changed. Each command therefore reports a change to its complete working directory:

- Each foreground run increases the workspace revision. This also occurs when the command fails, times out, or is cancelled.
- `WorkspaceCommandResult.workspace_revision` holds the new revision.
- The session publishes one `WorkspaceChangeEvent` with `operation='invalidate'`. Its `path` is the working directory relative to the workspace root. The root is `.`. A working directory outside the root gives the path `.`.
- The end of a command job also increases the revision. The first `start`, `poll`, `wait`, or `list` call that reports the end publishes the `invalidate` event.
- `NativeWorkspaceSession.follow_changes(source)` reports each change of the session `source` as an `invalidate` event of this session, until this session closes. Use it when another session runs the commands of an agent. A change in a session with another root gives the path `.`.

An `invalidate` event means that any file under `path` can have changed. Its `generation` is always `1`, because no single file generation applies. Do not compare file generations for `invalidate` events. A subscriber can do more work than necessary for an `invalidate` event, for example reload a complete directory.

Commands do not use the workspace write coordinator. A command and a file edit can change the same file at the same time.

## Run a job on a pseudoterminal

Set `pty=True` when a program must see a terminal. Examples are interactive prompts and programs that change their output for a terminal.

```python
started = await jobs.start(WorkspaceCommandJobRequest(command='python -i', pty=True, cols=100, rows=30))
await jobs.write(started.job_id, 'print(6 * 7)\r')
await jobs.resize(started.job_id, cols=132, rows=43)
```

A PTY job does not use the embedded shell. It runs the command through the platform shell:

- On Windows, `cmd.exe /d /s /c` runs the command on a pseudoconsole.
- On Unix, `/bin/sh -c` runs the command in a new session. The pseudoterminal is the controlling terminal of that session.

The shell syntax of a PTY job therefore differs from a foreground command and from a job without a PTY. Write the command for `cmd.exe` on Windows and for a POSIX shell on Unix. The `cwd` and `env` fields work the same for every job.

A terminal sends a carriage return for the Enter key. Send `\r` to answer a prompt. The terminal output contains escape sequences and echoes the input. Use `strip_ansi=True` to remove the escape sequences.

## Reap orphaned processes

A host process can stop without cleanup, for example after a crash or a hard kill. Its command processes can then continue to run. Ovid Native records these processes, so a later session can stop them.

### Process records

The records need a state directory. Give the session a `state_dir`. Without it, Ovid Native records nothing, and `reap_orphans()` stops nothing.

Each host process writes only its own file, `processes/<host pid>-<host start time>.record`, in the state directory. The file holds these values:

- the process ID and the start time of the host
- the boot ID on Linux
- one entry for each live command scope and job scope

An entry holds these values:

- the scope kind, `command` or `job`
- the `owner_tag` of the request
- a SHA-256 digest of the command text
- the scope start time
- the process group on Unix
- the process ID and the start time of each process in the scope

The file never holds the command text.

One shared sampler reads the processes of every scope each 500 ms. It reads only the members of each scope:

- On Windows, it lists the processes in the Job Object of each scope.
- On Linux, it reads `/proc` once and keeps the processes of the scope process groups.
- On macOS, it lists the processes of each scope process group.

The sampler writes the file only when the processes of a scope change. Each write uses a temporary file, a sync, and a rename. An entry goes away when its scope stops. The file goes away when the host has no scope left.

### Reap at open

Call `await session.reap_orphans()` once when the workspace opens. It reads each record file in `processes/` and ignores the file of the current host. For each file, it applies the first rule that matches:

1. The file is malformed or comes from another boot: reap deletes the file and signals no process.
2. The host still runs with the same start time: reap keeps the file and counts it in `skipped_live_owners`.
3. The host is gone: reap stops each recorded process whose identity still matches, then deletes the file.

Rule 2 makes sure that a second session on the same folder never stops the processes of the first session.

The identity of a process is its process ID and its start time. A process that reuses a recorded process ID has a different start time. Reap therefore never signals it.

On Unix, POSIX does not reuse a process group ID while the group has a member. A matching process in the recorded group therefore proves the group. Reap sends `SIGTERM` to that group, waits 500 ms, and then sends `SIGKILL`. This also stops group members that the sampler did not see. Reap sends `SIGKILL` to each other matching process. On Windows, reap terminates each matching process.

`reap_orphans()` returns a `WorkspaceReapReport` with these fields:

- `stopped`: one `ReapedProcess` for each stopped process, with its `pid`, its `owner_tag`, and a `command_hash_prefix` of 12 characters
- `skipped_live_owners`: the number of record files whose host still runs

The report never holds the command text. `CommandEngine.reap_orphans()` does the same for an engine that the application makes.

Reaping is explicit. An application that wants processes to outlive a crashed host does not call `reap_orphans()`. Call it after [`recover()`](files.md#recover-interrupted-edits), and log a report that is not empty. A tool can send its tool call ID as `owner_tag`, so the report names the call.

### Stop processes with the host

Two platforms also stop processes when the host dies, before a reap:

- On Windows, the Job Object of each scope has `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. The system stops every process of the job when the host dies.
- On Linux, each process that the host starts gets `PR_SET_PDEATHSIG` with `SIGKILL`. A child also exits at once if the host is gone before the child runs its program.

On Linux, the signal goes to the child when the thread that started it exits. Ovid Native therefore starts each process from a thread that lives as long as the host or the child.

### Limits of the records

- macOS has no parent-death signal. It relies on the records only.
- On Linux, `PR_SET_PDEATHSIG` stops only the direct children of the host. Their descendants rely on the records.
- A process that leaves its process group, for example with `setsid`, does not get the group signal. Reap stops it only while its recorded identity matches.
- The sampler can miss a process that lives for less than 500 ms.

## Limits and cleanup

- A session runs at most 8 jobs at the same time. A ninth `start` raises `CommandJobLimitError`. A job that stopped does not count.
- All jobs of a session keep at most 8 MiB of output together. When the total is full, a job drops more of its tail. A job never drops its head or the last 64 KiB of its tail, so many jobs together can keep more than 8 MiB.
- A stopped job stays available for 10 minutes. After that, the session removes the job and stops its remaining processes.
- `session.close()` stops every job and every process of each job.
- An unknown `job_id` raises `CommandJobNotFoundError`.

Ovid Native does not do these tasks:

- Jobs do not survive a restart of the host process.
- A job does not tell the model or the application when it prints or stops. `ShellJobs` from `ovid_native.shell.jobs` does this.
