# Project rules and Git facts

A coding agent works better when it knows the rules of the project and the state of its repository.
`ovid_native.discovery` reads both without a workspace session, an agent service, or a capability.

| Module | Contents |
| --- | --- |
| `ovid_native.discovery.instruction_files` | `load_instruction_files`, which finds files such as `AGENTS.md`, and `render_instruction_files`, which makes one text of them |
| `ovid_native.discovery.git` | `read_git_facts` and `read_git_branch`, which are safe in a folder that nobody trusts, and `render_git_facts`, which makes one text of the facts |

## Give both to an agent

```python
from pathlib import Path

from ovid_core.capabilities import InstructionSource, PerRunInstructions
from ovid_core.runtime.context import RunContext
from ovid_native.discovery.git import read_git_facts, render_git_facts
from ovid_native.discovery.instruction_files import (
    InstructionFilesRequest,
    load_instruction_files,
    render_instruction_files,
)


async def build_instructions(folder: Path) -> tuple[InstructionSource[None], ...]:
    found = await load_instruction_files(folder, InstructionFilesRequest(folder_names=('CLAUDE.md',)))
    for file in found.skipped:
        print(f'The agent does not know the rules in {file.path}: {file.reason}')

    async def describe_repository(_context: RunContext[None]) -> str:
        return render_git_facts(await read_git_facts(folder, trusted=False))

    return ('You are a coding agent.', render_instruction_files(found), PerRunInstructions(describe_repository))
```

Pass the result as `AgentDefinition.instructions`.
[`PerRunInstructions`](../guides/extend-an-agent.md#keep-one-text-for-each-run) reads the repository again for each run, and keeps the text equal in all requests of one run.

## Choose the instruction files

`load_instruction_files(folder, request)` reads the files for work in `folder`.
`InstructionFilesRequest` has these fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `first_files` | none | Paths that come before all other files, for example the rules of the user |
| `ancestor_names` | `('AGENTS.md',)` | Names to read in each folder from the outermost folder down to `folder` |
| `folder_names` | none | Names to read only in `folder`, for example `CLAUDE.md` or `.github/copilot-instructions.md` |
| `nested` | `None` | A [`NamedFileDiscoveryRequest`](discovery.md#find-files) for files below `folder`. Without it, the function does not look for them. |
| `root_marker` | `.git` | The nearest folder that contains this entry is the outermost folder |
| `fallback_root` | `None` | The outermost folder when no folder contains the marker |
| `max_bytes` | 1 MiB | The size limit of each file |

Without a marker and without a `fallback_root`, the function reads only `folder` itself.
Set a `fallback_root` only to a folder that belongs to the user.
A folder above it, for example a shared temporary folder, can contain a file of another person.

The result is an `InstructionFiles` with these fields:

- `files` contains each file with text, in the order of the table. The last file is the most specific one.
- `nested_paths` contains the relative paths of the files below `folder`. The function does not read these files.
- `nested_complete` is `False` when a limit of `nested` stopped the search.
- `skipped` contains each file that the function cannot read, with its path and a reason. Show it to the user.

These rules apply to `files`:

- A file that does not exist and an empty file are not in the result.
- When several files have the same text, only the last one stays.
- An unreadable file never stops the load. When your agent must not run without a file, look for it in `skipped`.

The function raises a `FileDiscoveryError` when `folder` is not a folder.
[Errors](discovery.md#errors) lists the subclasses.

## Render the instruction files

`render_instruction_files(found)` returns one text for the model:

```text
<project-rules>
Follow the rules in these files. A later file is more specific.
<file path="/workspace/AGENTS.md">
Use tabs.
</file>
</project-rules>
<folder-rules>
These files have more rules for their folders. Read the file before you change its folder:
- docs/AGENTS.md
</folder-rules>
```

It returns an empty text when `found` has no files and no nested paths.
Use the arguments `files_tag`, `files_text`, `nested_tag`, `nested_text`, and `incomplete_text` to change the words.
Write your own function when you need another form.

## Read the Git facts

`read_git_facts(folder, trusted=...)` returns a `GitFacts`:

| Field | Content |
| --- | --- |
| `root` | The top folder of the repository. It is `None` outside a repository, and when Git is not available. |
| `branch` | The branch name, or `HEAD` without a branch |
| `status` | The lines of `git status --porcelain=v1 -b`. The first line is the branch. |
| `recent_commits` | The last `max_commits` commits, one line each. The default is 5. |
| `status_withheld` | `True` when `status` and `recent_commits` are empty because a program could start |

`timeout_seconds` limits each Git process, and its default is 2 seconds.
The function never raises an error for a Git failure. The fact that Git did not give is empty.

`read_git_branch(folder)` returns only the branch name.

## Render the Git facts

`render_git_facts(facts)` returns one text for the model:

```text
Git repository root: /workspace
Git branch: main
Git status at the start of this run (porcelain v1):
## main
 M notes.txt
Recent commits:
1a2b3c4 Add the notes
```

It returns an empty text outside a repository.
`max_status` limits the lines of the status, and its default is 20. The text tells how many lines are missing.
When the status is withheld, the text tells the reason to the model.
Use the arguments `status_title` and `withheld_text` to change the words.

## Git in a folder that nobody trusts

A usual `git status` can run a program that the repository configures.
A person who opens a downloaded folder does not expect that, and the approvals of an agent do not see it.
These settings are examples:

- `core.fsmonitor` and the hook `post-index-change` start with `git status`.
- `filter.<name>.clean` starts when Git compares a changed file.
- `gpg.program` starts with `git log` when `log.showSignature` is on.
- A partial clone starts the command in `core.sshCommand` when an object is missing.

`trusted` is a required argument, so that you make this decision.
Pass `trusted=False` until the user says that the folder is safe.
The function then uses these rules:

1. It reads the configuration of the repository first, with all included files and the worktree configuration. This step starts no program.
2. It reads the status and the commits only when each setting of the repository is on a list of harmless settings. With another setting, it sets `status_withheld`.
3. It does not look for changed files in a submodule, because a submodule has its own configuration. A new commit in a submodule stays visible.

A setting that the list does not know withholds the status, also when it is harmless.
Tell the user that the status is missing, and ask for trust.

These rules apply also with `trusted=True`:

- `git` never comes from the project folder. [Find an installed program](discovery.md#find-an-installed-program) explains the search.
- No hook, no file monitor, and no signature program starts.
- Git never uses the network and never gets a missing object.
- A repository that is hidden in a folder of a clone, without the name `.git`, gives no facts.

With `trusted=True`, the filters of the repository can run.
The configuration of the user and of the system is always in effect, because the user controls it.

**Warning:** These rules prevent only that Git starts a program.
The texts still come from the project and go to the model.
A branch name, a file name, a commit message, or an instruction file can contain instructions of an attacker.
An instruction file can also be a link to a file outside the project.
Ask the user before you load the instruction files of a folder that nobody trusts, and keep the approvals on.
