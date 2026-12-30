# Workspace snapshots and undo

`ovid_native.snapshots` keeps the files of a workspace at a point in time.
An application uses the snapshots to undo the file changes of an agent.

The domain has four parts:

| Module | Contents |
| --- | --- |
| `ovid_native.snapshots.models` | `SnapshotStore`, the protocol for a store, and `RunSnapshot`, the record of one snapshot |
| `ovid_native.snapshots.git` | `GitSnapshotStore`, a store in a separate Git repository, and `DEFAULT_IGNORE_PATTERNS` |
| `ovid_native.snapshots.hook` | `SnapshotHook`, which takes the snapshots of each run, and `can_change_files` |
| `ovid_native.snapshots.undo` | `undo_last_turn`, which restores the files of the last turn, `build_undo_command`, which makes a server command of it, `plan_undo` and `apply_undo` for an undo of your own, and `plan_redo` for the way back |

Installation does not take snapshots.
The application creates a store, keeps the records of the snapshots, and adds the hook to an agent definition.

## Undo the last turn of an agent

A turn is a prompt with all runs that work on it.
An approval or a question ends a run, and the answer starts the next run of the same turn.

This example needs `git` on the `PATH`, a prepared `AgentFactory`, and an agent definition with file tools.
It keeps the conversation and the records in memory.
A real application writes them to its session storage.

```python
from dataclasses import replace
from pathlib import Path

from ovid_core.agents import AgentDefinition, AgentFactory
from ovid_core.persistence import InMemoryConversationStore
from ovid_core.runtime import ConversationId, RunId
from ovid_native.snapshots.git import GitSnapshotStore
from ovid_native.snapshots.hook import SnapshotHook
from ovid_native.snapshots.models import RunSnapshot
from ovid_native.snapshots.undo import undo_last_turn


class MemoryStore(InMemoryConversationStore):
    def __init__(self) -> None:
        super().__init__()
        self._snapshots: list[RunSnapshot] = []

    async def record_snapshot(self, snapshot: RunSnapshot) -> None:
        self._snapshots.append(snapshot)

    async def load_snapshots(self, conversation_id: ConversationId) -> list[RunSnapshot]:
        return [snapshot for snapshot in self._snapshots if snapshot.conversation_id == conversation_id]

    async def remove_snapshots(self, run_id: RunId) -> None:
        self._snapshots = [snapshot for snapshot in self._snapshots if snapshot.run_id != run_id]


async def run_and_undo(factory: AgentFactory, definition: AgentDefinition[None, str], root: Path) -> None:
    store = MemoryStore()
    snapshots = GitSnapshotStore(Path.home() / '.my-agent' / 'snapshots')
    hook = SnapshotHook[None](store=snapshots, root=root, record=store.record_snapshot)
    agent = await factory.build(replace(definition, hooks=(*definition.hooks, hook)))

    conversation_id, run_id = ConversationId.new(), RunId.new()
    try:
        result = await agent.run('Rename the module.', deps=None, conversation_id=conversation_id, run_id=run_id)
        await store.append(conversation_id, result.messages)
    finally:
        await hook.finish_run(conversation_id, run_id)

    undone = await undo_last_turn(hook, store, conversation_id)
    print(undone.paths, undone.conflicts)
```

`undo_last_turn(hook, records, conversation_id)` takes the last turn that changed files, and restores these files:

- It changes nothing when one of the files also changed outside the runs of the turn. The result then has these files in `conflicts`.
- It also takes back what the user changed in these files during a run, because a snapshot cannot tell who changed a file. This is not a conflict.
- It first keeps the present files as a snapshot. `backup_id` of the result is the ID of this snapshot.
- It names in `skipped` the changed paths that it left as they are, for example a cloned repository.
- It removes the records of the turn, so the next call undoes the turn before it.
- An empty result tells that no turn is left.
- It raises `AgentRunError` while the `after` snapshot of the last run is not recorded.
- It does not change the messages of the conversation, so the model still sees the changes in them.

`records` is an implementation of the protocol `SnapshotRecords` with three methods:

- `load_snapshots` and `remove_snapshots` keep the records of the hook.
- `load_tree` returns the conversation. A [`ConversationTreeStore`](../api/persistence.md#conversation-trees) already has it. A store with a linear history returns `build_linear_tree(conversation_id, messages)` with all messages, not only the compacted history.

[Turns](../api/persistence.md#turns) describes which runs belong to one turn.
A run without a message in the conversation is a turn of its own.
For a stdio server, pass `build_undo_command(hook, records)` to `commands`.
The command has the ID `undo`, and its argument is `conversation_id`.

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
The denial contains the reason.
A failure of the `after` snapshot raises `SnapshotError` from `finish_run`, and the application decides if it stops the run.
In a server, the session hook runner logs this failure.
Without an available store, the runs continue without snapshots.

`can_change_files(call)` contains the rule for the tool calls:

- A call can change files when its effect kind is not `read` and its replay value is `unsafe`.
- An MCP call always can change files, because its server can give a wrong hint.
- The `run_code` call of the code mode cannot change files. Each tool call of the script reaches the hook separately.

[Declaring tool effects](../api/extensions.md#declaring-tool-effects) explains the effect values.

## Plan an undo

Use `plan_undo` when you need another behavior, for example an undo of several turns, or an undo that ignores conflicts.
`plan_undo(store, root=..., snapshots=...)` changes no files.
Give it the `RunSnapshot` records of the runs to undo, in the order in which the hook recorded them.
First ask `hook.has_unfinished_run(conversation_id)`, and refuse the undo when it returns `True`.
The `after` snapshot is not recorded then, so the plan cannot find the conflicts.
The function finds the first and the last snapshot of each run.
To undo the last turn only, pass the records of the `run_ids` in the last value of [`get_turns`](../api/persistence.md#turns).
The result has these fields:

- `snapshot_id` is the first snapshot of the first run. It is `None` when `snapshots` is empty.
- `paths` contains the paths that the runs changed. A file that only the user changed between two runs is not in `paths`.
- `conflicts` contains each of these paths that also changed outside the runs: between two of them, or after the last one.

A run without an `after` snapshot compares with the workspace now.
A change after such a run is not a conflict, because the store cannot separate the changes of the user from the changes of the run.
For the same reason, a change of the user during a run is not a conflict.

Pass the plan to `apply_undo(store, root=..., plan=...)` to do the undo.
It restores the files also when the plan has conflicts, so look at `conflicts` first.
It returns the plan that is done:

- `backup_id` is the snapshot of the workspace directly before the restore.
- `paths` contains the restored paths. A path that did not exist at the time of the snapshot is removed.
- `skipped` contains the paths that stay as they are, because the store cannot restore them.

`restore` of the Git store checks all targets before the first change, for example the write access to each folder.
When a restore fails later, `apply_undo` puts the files back and raises `SnapshotError`.

## Take an undo back

Keep the result of `undo_last_turn` or `apply_undo` in your storage.
`plan_redo(store, root=..., undone=...)` makes a plan that restores the files from directly before this undo:

```python
from pathlib import Path

from ovid_native.snapshots.models import SnapshotStore
from ovid_native.snapshots.undo import UndoPlan, apply_undo, plan_redo


async def redo(store: SnapshotStore, root: Path, undone: UndoPlan) -> UndoPlan:
    plan = await plan_redo(store, root=root, undone=undone)
    if plan.conflicts:
        return plan
    return await apply_undo(store, root=root, plan=plan)
```

Each file that changed after the undo is a conflict.
The plan is empty when the undo restored no file.

## Configure the Git store

`GitSnapshotStore` keeps the snapshots of many workspaces in one bare Git repository below its folder.
It never writes to the repository of the project.
Each workspace has its own ref, and each process has its own index of the workspace, so a snapshot reads only the changed files.
Several processes can use one store for the same folder at the same time.
A process that starts takes over the index of an ended process, and removes the other ones.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `folder` | required | The folder of the repository and the indexes |
| `excluded_folders` | none | Folders that a snapshot never holds, for example the state folder of the application |
| `ignore_patterns` | `DEFAULT_IGNORE_PATTERNS` | More patterns in the `.gitignore` format, for all workspaces of the store |
| `author_name`, `author_email` | `Agent`, `snapshots@agent.invalid` | The author of the commits |
| `message` | `workspace snapshot` | The message of the commits |
| `ref_prefix` | `refs/snapshots` | The start of the ref names |

The store always excludes its own folder.
The ignore rules of the project apply too, so an undo does not restore ignored files:

- The `.gitignore` files of the workspace apply.
- In a repository, the `.gitignore` files from the top of the repository down to the workspace and the file `.git/info/exclude` also apply.
- A rule from outside the workspace that ignores the complete workspace does not apply. Otherwise, a snapshot would be empty.
- `ignore_patterns` are stronger than the rules from outside the workspace, and weaker than the `.gitignore` files in it.

A snapshot keeps its rules. An undo never removes a file that these rules ignored, also when a run changed the rules.
A new pattern does not remove a file that the snapshots of this process already hold. It applies when the next process starts.

The store uses only a `git` program that is installed outside the workspace, from an absolute entry of the `PATH`.
`is_available(root)` is `False` when it finds no such program.
Each other failure raises `SnapshotError` from `ovid_native.snapshots.errors`.
A cancelled call waits until its Git processes stop.
The calls of one store run one after the other.
Do not use two stores with the same folder in one process at the same time, because they share an index.

## Isolation from the project

The store does not start a program that the project or the user configures for Git:

- It does not read the Git configuration of the project, of the user, or of the system.
- It never starts a `git` program from the workspace.
- It removes each `GIT_*` variable of the host process from the environment of its Git processes.
- It runs no hooks.
- It starts no Git process in a nested repository or a submodule, so the configuration there has no effect.

## Limits

- A snapshot holds only the current commit ID of a nested repository, not its files. An undo does not change these files.
- An undo does not remove a nested repository that the run created. `restore` skips its path and returns it.
- A snapshot skips a file or folder that Git cannot read, for example without read permission, and a nested repository without a commit. An undo does not change it.
- An undo skips a file whose present content the store cannot hold, for example a file that is ignored now.
- Git still reads the ignore file and the attributes file of the user, for example `~/.config/git/ignore`. These files cannot start a program.
- The line ending rules in the `.gitattributes` files of the workspace apply to restored files.
- The store never deletes old snapshots. `git gc` in the repository of the store keeps them.

## Write your own store

Implement the `SnapshotStore` protocol to keep the snapshots in another place.
`SnapshotHook` and `plan_undo` accept each implementation.
`restore` can return the paths that it did not restore. `None` tells that it restored all of them.
Raise `SnapshotError` when the store cannot do its work.
