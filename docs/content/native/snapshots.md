# Workspace snapshots and undo

`ovid_native.snapshots` keeps the files of a workspace at a point in time.
An application uses the snapshots to undo the file changes of an agent run.

The domain has four parts:

| Module | Contents |
| --- | --- |
| `ovid_native.snapshots.models` | `SnapshotStore`, the protocol for a store, and `RunSnapshot`, the record of one snapshot |
| `ovid_native.snapshots.git` | `GitSnapshotStore`, a store in a separate Git repository, and `DEFAULT_IGNORE_PATTERNS` |
| `ovid_native.snapshots.hook` | `SnapshotHook`, which takes the snapshots of each run, and `can_change_files` |
| `ovid_native.snapshots.undo` | `plan_undo`, which finds the paths to restore and the conflicts, and `UndoPlan` |

Installation does not take snapshots.
The application creates a store and adds the hook to an agent definition.
The application also owns the records of the snapshots, the undo command, and its text.

## Undo the last run of an agent

This example needs `git` on the `PATH`, a prepared `AgentFactory`, and an agent definition with file tools.
It keeps the records in a list.
A real application writes them to its session storage.

```python
from dataclasses import replace
from pathlib import Path

from ovid_core.agents import AgentDefinition, AgentFactory
from ovid_core.runtime import ConversationId, RunId
from ovid_native.snapshots.git import GitSnapshotStore
from ovid_native.snapshots.hook import SnapshotHook
from ovid_native.snapshots.models import RunSnapshot
from ovid_native.snapshots.undo import plan_undo


async def run_and_undo(factory: AgentFactory, definition: AgentDefinition[None, str], root: Path) -> None:
    records: list[RunSnapshot] = []

    async def record(snapshot: RunSnapshot) -> None:
        records.append(snapshot)

    store = GitSnapshotStore(Path.home() / '.my-agent' / 'snapshots')
    hook = SnapshotHook[None](store=store, root=root, record=record)
    agent = await factory.build(replace(definition, hooks=(*definition.hooks, hook)))

    conversation_id, run_id = ConversationId.new(), RunId.new()
    try:
        await agent.run('Rename the module.', deps=None, conversation_id=conversation_id, run_id=run_id)
    finally:
        await hook.finish_run(conversation_id, run_id)

    plan = await plan_undo(store, root=root, snapshots=records)
    if plan.snapshot_id is not None and not plan.conflicts:
        await store.restore(root, plan.snapshot_id, plan.paths)
```

## Take the snapshots of a run

`SnapshotHook` takes the `before` snapshot of a run before the first tool call that can change files.
A run without such a call gets no snapshot.
The hook gives each snapshot to `record` as a `RunSnapshot` with these fields:

- `conversation_id` and `run_id` identify the run.
- `stage` is `before` or `after`.
- `snapshot_id` is the ID that the store returned.

`SnapshotHook` is also a session hook. Give the same object to `AgentRegistration.session_hooks`:

```python
AgentRegistration(id='editor', description='Edit the project.', agent=agent, session_hooks=(hook,))
```

Then the server takes the `after` snapshot at the end of each run, also after a failed or cancelled run.
This snapshot has no time limit, and the conversation accepts no other run before it is recorded.
An agent without a server has no session. Call `finish_run(conversation_id, run_id)` after each of its runs.
Only a run with a `before` snapshot gets an `after` snapshot.

A failure of the `before` snapshot denies the tool call, so no change occurs without a snapshot.
A failure of the `after` snapshot raises `SnapshotError` from `finish_run`, and the application decides if it stops the run.
In a server, the session hook runner logs this failure.
Without an available store, the runs continue without snapshots.

`can_change_files(call)` contains the rule for the tool calls:

- A call can change files when its effect kind is not `read` and its replay value is `unsafe`.
- An MCP call always can change files, because its server can give a wrong hint.
- The `run_code` call of the code mode cannot change files. Each tool call of the script reaches the hook separately.

[Declaring tool effects](../api/extensions.md#declaring-tool-effects) explains the effect values.

## Plan an undo

`plan_undo(store, root=..., snapshots=...)` changes no files.
Give it the `RunSnapshot` records of the runs to undo, in the order in which the hook recorded them.
First ask `hook.has_unfinished_run(conversation_id)`, and refuse the undo when it returns `True`.
The `after` snapshot is not recorded then, so the plan cannot find the conflicts.
The function finds the first and the last snapshot of each run.
To undo the last run only, pass the records with its `run_id`.
The result has these fields:

- `snapshot_id` is the first snapshot of the first run. It is `None` when `snapshots` is empty.
- `paths` contains the paths that the runs changed. A file that the user changed between two runs is not in `paths`.
- `conflicts` contains each of these paths that changed after the last run.

A run without an `after` snapshot compares with the workspace now.
Such a last run has no conflicts, because the store cannot separate the changes of the user from the changes of the run.

Pass `snapshot_id` and `paths` to `store.restore()` to do the undo.
A path that the snapshot does not hold is removed.

## Configure the Git store

`GitSnapshotStore` keeps the snapshots of many workspaces in one bare Git repository below its folder.
It never writes to the repository of the project.
Each workspace has its own ref and its own index, so a snapshot reads only the changed files.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `folder` | required | The folder of the repository and the indexes |
| `excluded_folders` | none | Folders that a snapshot never holds, for example the state folder of the application |
| `ignore_patterns` | `DEFAULT_IGNORE_PATTERNS` | More patterns in the `.gitignore` format, for all workspaces of the store |
| `author_name`, `author_email` | `Agent`, `snapshots@agent.invalid` | The author of the commits |
| `message` | `workspace snapshot` | The message of the commits |
| `ref_prefix` | `refs/snapshots` | The start of the ref names |

The store always excludes its own folder.
The `.gitignore` files of the workspace apply too, so an undo does not restore ignored files.
A new pattern does not remove a file that the index of the workspace already holds.

The store uses only a `git` program that is installed outside the workspace, from an absolute entry of the `PATH`.
`is_available(root)` is `False` when it finds no such program.
Each other failure raises `SnapshotError` from `ovid_native.snapshots.errors`.
A cancelled call waits until its Git processes stop.
Do not start two calls for the same workspace at the same time, because Git locks the index.

## Isolation from the project

The store does not start a program that the project or the user configures for Git:

- It does not read the Git configuration of the project, of the user, or of the system.
- It never starts a `git` program from the workspace.
- It removes each `GIT_*` variable of the host process from the environment of its Git processes.
- It runs no hooks.
- It starts no Git process in a nested repository or a submodule, so the configuration there has no effect.

## Limits

- A snapshot holds only the current commit ID of a nested repository, not its files. An undo does not change these files.
- An undo cannot remove a nested repository that the run created. `restore` raises `SnapshotError` for its path.
- A snapshot fails when the workspace contains a nested repository without a commit.
- Git still reads the ignore file and the attributes file of the user, for example `~/.config/git/ignore`. These files cannot start a program.
- The line ending rules in the `.gitattributes` files of the workspace apply to restored files.
- The store never deletes old snapshots.

## Write your own store

Implement the `SnapshotStore` protocol to keep the snapshots in another place.
`SnapshotHook` and `plan_undo` accept each implementation.
Raise `SnapshotError` when the store cannot do its work.
