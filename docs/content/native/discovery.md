# File and program discovery

`ovid_native.discovery` finds and reads text files outside a workspace session, for example `AGENTS.md` files.
It also finds an installed program that a project folder cannot replace.
These functions need no agent service and no capability.

## Read known files

`read_text_files()` reads the UTF-8 files of a list of paths in one call:

```python
from pathlib import Path

from ovid_native.discovery.operations import read_text_files


batch = await read_text_files((Path('/workspace/AGENTS.md'), Path('/workspace/CLAUDE.md')))
for file in batch.files:
    print(file.path, len(file.content))
for file in batch.skipped:
    print(f'{file.path}: {file.reason}')
```

The function leaves out a file that does not exist.
A file that it cannot read does not stop the call.
Such a file is in `skipped` with its path and a reason that a user can read:

- The process has no permission to read the file.
- The path is a folder, a named pipe, or a device.
- The path has a loop of symbolic links, or one of its parents is a file.
- The content is not valid UTF-8 text.
- The file has more than `max_bytes` bytes.

`max_bytes` applies to each file, and its default is 1 MiB.
The content has `\n` line ends.

## Find files

`find_ancestor_entry()` returns the nearest folder that contains an entry, from `start` up to the root of the file system:

```python
from ovid_native.discovery.operations import find_ancestor_entry


repository = await find_ancestor_entry(start=Path('/workspace/packages/app'), name='.git')
```

`discover_named_files()` returns the relative paths of all files with one name below a folder:

```python
from ovid_native.discovery.models import DEVELOPMENT_DIRECTORY_EXCLUSIONS, NamedFileDiscoveryRequest
from ovid_native.discovery.operations import discover_named_files


result = await discover_named_files(
    root=Path('/workspace'),
    request=NamedFileDiscoveryRequest(filename='AGENTS.md', exclude_directories=DEVELOPMENT_DIRECTORY_EXCLUSIONS),
)
```

The walk obeys the ignore rules of the repository, and it skips hidden folders and folder links.
It looks for the name directly in each folder, so an ignore rule for the file does not hide it.
A file in an ignored folder stays hidden.
`exclude_directories` names more folders to skip, and its default is empty.
`DEVELOPMENT_DIRECTORY_EXCLUSIONS` contains common build folders and cache folders.
The request limits the depth, the number of results, and the run time.
`result.completion` tells whether a limit stopped the walk.

[Project rules and Git facts](project.md) shows a function that combines these steps for the instruction files of an agent.

## Find an installed program

`find_program()` returns the absolute path of a program, and it never returns a program of the project folder:

```python
from ovid_native.discovery.programs import find_program


git = find_program('git', outside=Path('/workspace'))
```

Use this path to start a program for the user in a folder that can contain hostile files.
A start by name is not safe there, because the search can find a file of the project first:

- Windows searches the working directory before `PATH`.
- An empty entry or a relative entry of `PATH`, for example `.`, is a folder of the project.

The function uses only the absolute entries of `PATH`.
It skips an entry in the project folder, and a link into the project folder.
It returns `None` when no other folder contains the program.
When the project folder is the root of the file system, each program is in the project folder and the result is `None`.

## Errors

The functions raise a subclass of `FileDiscoveryError` from `ovid_native.discovery.errors`:

- `FileDiscoveryConfigurationError` reports an argument that is not valid.
- `FileDiscoveryPathError` reports a start folder or a root that is not a folder.
- `FileDiscoveryReadError` reports an ancestor that the process cannot inspect.
- `FileDiscoveryCancelledError` reports a cancelled call.
