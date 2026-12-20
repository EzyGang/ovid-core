# Workspace search

`ovid_native.search` embeds ripgrep's Rust crates for bounded text search and uses the shared native workspace scanner for path discovery. It does not spawn an `rg` process.

## Install and activate

Declare the search profile in application metadata:

```toml
[project]
dependencies = [
  "ovid-native[search]>=0.3.0,<0.4.0",
]
```

Installation exposes the module. It does not add tools to an agent. Bind the search capability to an explicitly named
workspace service:

```python
from pathlib import Path

from ovid_core.agents import AgentDefinition
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from ovid_native.search import SearchCapability
from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding


workspace = NativeWorkspaceSession(root=Path('/workspace/project'))

definition = AgentDefinition[AppDependencies, str](
    model=ModelRef(name='primary'),
    deps_type=AppDependencies,
    output_type=str,
    services=AgentServices((create_workspace_binding(workspace),)),
    capabilities=(SearchCapability(),),
)
```

`SearchCapability` contributes one instruction block and two essential read tools:

| Tool | Default timeout | Effect | Purpose |
| --- | --- | --- | --- |
| `glob` | 5 seconds | `read`, `safe` | Find files and directories through exact paths, directories, or glob patterns |
| `grep` | 30 seconds | `read`, `safe` | Search UTF-8 file content with literal, Rust regex, or PCRE2 matching |

`SearchCapability(workspace='default')` selects the named binding. Its constructor does not accept a root or provider.
`SearchCapability(defer_loading=True)` hides both tools until the model calls `load_capability` with the ID `ovid_native.search`.

The table shows the default wire names.
The tool IDs are `ovid_native.search.glob` and `ovid_native.search.grep`.
The `wire_names` and `descriptions` keys are `glob` and `grep`.
The default instructions name the default wire names, so set `instructions` when you rename a tool.
Refer to [Tool identity and tool text](index.md#tool-identity-and-tool-text).

Both tools use normal read approval metadata. Omitting `SearchCapability` contributes neither tool.
The Effect column shows the `ToolEffect` of each tool.
[Declaring tool effects](../api/extensions.md#declaring-tool-effects) explains the values.

## Discover paths

```python
from pathlib import Path

from ovid_native.search import GlobRequest, SearchEngine


search = SearchEngine(root=Path('/workspace/project'))


result = await search.glob(
    GlobRequest(
        patterns=('src/**/*.py', 'tests'),
        file_type='file',
        order='modified_desc',
        limit=200,
    )
)

for match in result.matches:
    print(match.path, match.modified_at)
```

Each pattern can identify an exact file, directory, or glob.
The scanner removes overlapping selections.
Path ordering sorts relative paths in ascending order.
Modification ordering sorts the newest entries first.
It uses the relative path to resolve ties.

Directories end with `/` and have `file_type='directory'`.
`completion='complete'` proves that the scanner exhausted the selection.
`file_limit_reached` and `deadline_reached` describe partial scans.
`truncated=True` means that another qualifying entry can exist.

## Search content

```python
from ovid_native.search import GrepRequest, SearchScanOptions


result = await search.grep(
    GrepRequest(
        pattern=r'class\s+\w+',
        scan=SearchScanOptions(paths=('src/**/*.py',)),
        mode='regex',
        file_limit=20,
        matches_per_file=20,
        context_before=1,
        context_after=1,
    )
)

for file in result.files:
    for match in file.matches:
        print(file.path, match.range.start.line, match.line_text)
```

Direct calls default to strict `mode='regex'`.
The `grep` agent tool defaults to `mode='auto'`.
Auto mode retries the complete pattern as literal text only after Rust regex and PCRE2 reject it.
The result then sets `interpreted_as_literal=True`.

In Hashline mode, the `grep` tool validates each exact result line through the observation service.
It renders `[path#tag]` and `LINE:hash|text`.
These lines can authorize an edit.
Truncated lines and incomplete source claims cannot authorize an edit.
`glob` returns only paths and creates no observation.

In Hashline mode, the `grep` tool sends the model the rendered lines and then one notice line for each fact that the lines do not show.
The notices come in this order, and each one appears only when it applies:

- `PATH: SHOWN of TOTAL matches shown.` for a file whose matches were cut by `matches_per_file`, where `TOTAL` ends with `+` when the count is not exact.
- `PATH: only the first SEARCHED of TOTAL bytes searched.` for a file that was searched only in part.
- `No matching files at this file_offset (N in total).` when the page is empty but other files match.
- `No matches (N files searched).` when no file matches.
- `The pattern was searched as a literal string.` when auto mode fell back to a literal pattern.
- `Skipped files: N binary, N not UTF-8, N too large.`, which lists only the counts that are not zero.
- `Incomplete: the scan file limit was reached.` or `Incomplete: the search timed out.`
- `More files may match: continue with file_offset=N.` when the result supplies `next_file_offset`.

In Hashline mode, the tool result `metadata` holds the full structured result under `result`, for user interfaces.
Ovid Core never sends `metadata` to the model.
In the plain presentation, the model receives the full structured result as JSON content, without notice lines.
In both presentations, `metadata` holds the receipts of the editable lines under `observations`.
Refer to [Restore observations after a restart](files.md#restore-observations-after-a-restart).
A [`run_code` script](../guides/code-mode.md) call returns the structured result under `result` (`GlobToolContent` or `GrepToolContent`), without Hashline tags, notice lines, or `metadata`.

Pattern modes:

- `regex` tries Rust regex first, then PCRE2 for features such as lookaround and backreferences. Invalid patterns raise `SearchPatternError`.
- `literal` escapes the complete pattern and uses Rust regex.
- `auto` follows regex behavior and falls back to a complete literal pattern after both regex engines reject it.

Case-sensitive matching is the default. Set `multiline=True` to permit matches across line boundaries.

## Pagination and coverage

Grep pages by matching file.
`file_offset` skips matching files.
`file_limit` bounds the returned files.
`matches_per_file` prevents one frequent file from consuming the response.
Continue with `next_file_offset` when the result supplies it.

Each file reports:

- `total_matches` and `total_matches_exact`
- `matches_truncated`
- searched and total byte counts
- whether byte coverage is complete

Files above `max_file_bytes` use `large_file_mode='prefix'` by default.
Prefix mode searches exactly the allowed prefix and sets `coverage.complete=False`.
Skip mode does not search oversized files.
It increments `skipped_large_files`.
The operation skips binary and non-UTF-8 files and counts them separately.

`files_with_matches_exact=False`, incomplete completion, or partial file coverage means absence is unproven.

## Search saved tool output

Give `SearchCapability` an `artifacts` store from `ovid_core.artifacts` to search the full text of long tool output:

```python
capability = SearchCapability(artifacts=store)
```

With a store, the `grep` tool accepts `artifact://<id>` addresses in `scan.paths`.
The tool finds each artifact of the current conversation in the store.
It searches the artifact file with the same matcher and returns the same result shape as a workspace search.
The result names each file by its address.

- The file-byte limit for an artifact is 1 GiB, so the search reads the complete file.
- An unknown address, or the address of an artifact of another conversation, raises `SearchPathError`.
- One search cannot mix artifact addresses with workspace paths. Search them in separate calls.
- The `grep` description names `artifact://` only when the capability has a store.

Without a store, `grep` treats an `artifact://` entry as a workspace path.

## Workspace policy

Search and AST operations share these rules:

- The application supplies an explicit workspace root.
- Results contain relative paths with `/` separators.
- The scanner rejects absolute paths and parent traversal.
- The scanner does not follow descendant directory symlinks.
- Explicit file symlinks must resolve inside the workspace.
- The scanner respects `.ignore`, `.gitignore`, and repository excludes by default.
- The scanner disables global Git ignores for deterministic behavior.
- The scanner always excludes `.git`.
- The scanner excludes hidden files and the directory names in `exclude_directories` by default.
- The default of `exclude_directories` is `('node_modules',)`.
- Each `exclude_directories` entry is one path component, for example `vendor`.
- A selected path that contains an excluded name keeps that name in the scan, for example `node_modules/pkg`.
- Engine limits bound files, bytes, matches, context, line width, and time.

Set the corresponding request fields to include hidden files, ignore repository rules, or change `exclude_directories`.
`GlobRequest` has the field `exclude_directories`. `GrepRequest` has it in `scan`.
Set `exclude_directories=()` to search `node_modules`.

## Engine ceilings

`SearchLimits` sets application-owned ceilings for:

- scan entries and glob results
- grep files and retained matches
- matches per file and bytes per file
- context lines and displayed line characters
- operation timeouts

Requests can choose lower values.
The grep tool bounds `file_limit`, `matches_per_file`, `context_before`, `context_after`, and `timeout_seconds` by the default `SearchLimits`.
The tool schema shows each bound as its maximum, and a model value above it fails tool argument validation.
The engine request model has no such bound, so an application can set higher `SearchLimits`.
A request above an engine ceiling raises `SearchLimitError` before native work begins.

Cancelling the awaiting task signals the native operation.
Native traversal, reads, and match collection check the same cancellation state.
