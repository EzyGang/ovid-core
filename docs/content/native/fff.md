# Warm indexed FFF search

`ovid_native.fff` provides typo-resistant path ranking and repeated content search through a long-lived `fff-search` index. Use it with native workspace search when an agent needs fuzzy discovery or repeated queries over the same repository.

## Install and activate

Declare the FFF profile in application metadata:

```toml
[project]
dependencies = [
  "ovid-native[fff]>=0.3.1,<0.4.0",
]
```

Installation exposes the module. It does not add tools to an agent. FFF initializes lazily from the shared workspace
when a selected tool first needs the index:

```python
from pathlib import Path

from ovid_core.agents import AgentDefinition
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from ovid_native.fff import FffCapability
from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding


workspace = NativeWorkspaceSession(root=Path('/workspace/project'))

definition = AgentDefinition[AppDependencies, str](
    model=ModelRef(name='primary'),
    deps_type=AppDependencies,
    output_type=str,
    services=AgentServices((create_workspace_binding(workspace),)),
    capabilities=(FffCapability(),),
)
```

By default, `FffCapability` is a deferred capability with the ID `ovid_native.fff`.
The model cannot see or call the FFF tools at the start of a run.
The model must first call the `load_capability` tool with the ID `ovid_native.fff`.
Pydantic AI refuses an earlier call and tells the model to load the capability.
`FffCapability(defer_loading=False)` makes the FFF tools ready at the start of a run.
Use it when FFF is the primary search, so that the model does not spend a request on `load_capability`.

After the load, `FffCapability` contributes these essential-read tools:

| Tool | Default timeout | Effect | Purpose |
| --- | --- | --- | --- |
| `find_files` | 10 seconds | `read`, `safe` | Rank files or directories by approximate path |
| `grep` | 10 seconds | `read`, `safe` | Search content with plain, regex, fuzzy, or automatic matching |
| `multi_grep` | 10 seconds | `read`, `safe` | Search several literal naming variants with OR semantics |

The table shows the default wire names.
The tool IDs are `ovid_native.fff.find_files`, `ovid_native.fff.grep`, and `ovid_native.fff.multi_grep`.
Use `wire_names`, `descriptions`, and `instructions` to change the model-facing text.
Refer to [Tool identity and tool text](index.md#tool-identity-and-tool-text).
The default FFF instructions name the current wire names of the enabled tools.

The Effect column shows the `ToolEffect` of each tool.
[Declaring tool effects](../api/extensions.md#declaring-tool-effects) explains the values.

Omitting `FffCapability` contributes no FFF tools. Call `await workspace.close()` when the agent lifetime ends.
Applications using the direct provider API can construct and own an engine separately:

```python
from ovid_native.fff import FffEngine


fff = FffEngine(root=Path('/workspace/project'))
await fff.wait_ready()
```

## Find approximate paths

```python
from ovid_native.fff import FffConstraints, FffFindRequest


result = await fff.find(
    FffFindRequest(
        query='credentail resolver',
        constraints=FffConstraints(include=('src/',), exclude=('tests/',)),
        kind='file',
        limit=20,
    )
)

for match in result.matches:
    print(match.path, match.exact_match, match.git_status)
```

Use one or two short query terms.
Multiple terms narrow one ranked search.
Set `kind` to `file`, `directory`, or `any`.
Directory paths end with `/`.
Continue from `next_offset` when the result supplies it.

Result order carries the FFF ranking.
`exact_match` identifies an exact path match without exposing unstable scoring details.

## Complete a path that the user types

`complete_path(provider, text, limit=20)` finds the files and folders for a text in an input field, for example after `@`:

```python
from ovid_native.fff import complete_path


completion = await complete_path(workspace.fff, 'src/', limit=20)
for match in completion.matches:
    print(match.path, match.kind)
if not completion.matches and not completion.index_complete:
    print('The index is not ready. Try again.')
```

The function uses these rules:

- A text finds files and folders with a similar path, in the FFF ranking.
- A text that ends with `/` finds the folder with this name and all paths below it. A relative folder name matches at each depth, so `app/` also finds `src/app/`.
- A path that is equal to the text is not a match, because the user already typed it.
- FFF cannot search for a text without a letter or a digit, or for a folder name with a space. The result then has no matches and does not raise an error.

`index_complete` is `False` while FFF still reads the workspace.
A later call can then find more paths.

The function needs a workspace session with the FFF operation.
It does not need `FffCapability`.

## Search indexed content

```python
from ovid_native.fff import FffGrepRequest


result = await fff.grep(
    FffGrepRequest(
        query=r'class\s+CredentialResolver',
        mode='regex',
        limit=20,
        matches_per_file=10,
        context_before=1,
        context_after=1,
    )
)

for match in result.matches:
    print(match.path, match.line_number, match.line)
```

Modes:

- `plain` performs literal text matching.
- `regex` validates the expression before native search. An invalid expression raises `FffPatternError`. The error message tells the model to send mode `plain` or to escape the special characters.
- `fuzzy` performs approximate content matching and marks results as approximate.
- `auto` searches a valid regular expression as regex and other text as plain text, then retries with fuzzy matching when the selected mode produces no page.

`actual_mode`, `fallback_from`, and `approximate` report how the query ran.
Matches use one-based line and column values.
`byte_offset` is the zero-based byte offset of the matched line.
`match_ranges` contains zero-based byte ranges in the matched line.

In Hashline mode, FFF content tools send exact indexed lines to the observation service.
They also send the stable view revision.
The service then renders editable locators.
A stale revision or changed line produces no misleading tag.
Fuzzy matches and auto-fallback approximate matches cannot authorize edits.
`find_files` returns only paths.

In Hashline mode, the FFF `grep` and `multi_grep` tools send the model the rendered lines and then one notice line for each fact that the lines do not show.
The notices come in this order, and each one appears only when it applies:

- `No matches (N files searched).` when no file matches.
- `No MODE matches, so ACTUAL matching was used.` when auto mode fell back, for example `No plain matches, so fuzzy matching was used.`
- `Incomplete: the search time budget was reached.` when `completion` is `time_budget_reached`.
- `Incomplete: the file index is still building, so some files were not searched.` when `completion` is `index_incomplete`.
- `More files may match: continue with file_offset=N.` when the result supplies `next_file_offset`.

In Hashline mode, the tool result `metadata` holds the full structured result under `result`, for user interfaces.
Ovid Core never sends `metadata` to the model.
In the plain presentation, the model receives the full structured result as JSON content, without notice lines.
In both presentations, `metadata` holds the receipts of the editable lines under `observations`.
Refer to [Restore observations after a restart](files.md#restore-observations-after-a-restart).
A [`run_code` script](../guides/code-mode.md) call returns the structured result under `result` (`FffFindToolContent`, `FffGrepToolContent`, or `FffMultiGrepToolContent`), without Hashline tags, notice lines, or `metadata`.
A script search of saved tool output returns the basic `grep` result in that field.

## Search naming variants together

```python
from ovid_native.fff import FffMultiGrepRequest


result = await fff.grep_multiple(
    FffMultiGrepRequest(
        patterns=('CredentialResolver', 'credential_resolver', 'credentialResolver'),
        limit=20,
    )
)
```

`grep_multiple` searches all patterns in one indexed operation.
Patterns are literals, including regex punctuation.
The result shape and file-offset pagination match `grep`.

## Search saved tool output

Give `FffCapability` an `artifacts` store from `ovid_core.artifacts` to search the full text of long tool output:

```python
capability = FffCapability(artifacts=store)
```

With a store, the `grep` and `multi_grep` tools accept `artifact://<id>` addresses in `constraints.include`.
An artifact is not in the index, so these tools search its file with the basic grep matcher.
The result has the basic `grep` shape. Refer to [Search saved tool output](search.md#search-saved-tool-output).

- `plain` and `fuzzy` modes search an artifact as literal text. `regex` and `auto` keep their meaning.
- `multi_grep` finds the lines that contain any of its literal patterns.
- `smart_case`, `file_offset`, `limit`, `matches_per_file`, context, and timeout fields keep their meaning.
- An unknown address, or the address of an artifact of another conversation, raises `SearchPathError`.
- One search cannot mix artifact addresses with other include globs.
- The tool descriptions name `artifact://` only when the capability has a store.

## Pagination and indexed coverage

FFF content results page by searched file.
`file_offset` selects the starting file.
`limit` bounds the page.
Continue from `next_file_offset` when the result supplies it.
`matches_per_file` bounds frequent files.

`completion` has four values:

- `complete` means the current indexed and searchable universe was exhausted.
- `page_limit_reached` means another file page may exist.
- `time_budget_reached` means the configured search budget ended before completion.
- `index_incomplete` means initial indexing had not completed.

`indexed_files` counts indexed paths.
`searchable_files` counts files that remain after binary, size, and index filtering.
An empty FFF result does not prove workspace-wide absence.
Use native `glob` or `grep` when exact scan coverage matters.

## Configure lifecycle and limits

```python
from ovid_native.fff import FffConfig, FffEngine, FffLimits


fff = FffEngine(
    root=Path('/workspace/project'),
    config=FffConfig(
        watch=True,
        enable_content_indexing=True,
        enable_mmap_cache=False,
        initial_scan_timeout_seconds=30.0,
        search_timeout_seconds=5.0,
        refresh='watch',
        command_settle_seconds=0.3,
    ),
    limits=FffLimits(
        max_results=200,
        max_matches_per_file=100,
        max_file_bytes=10 * 1024 * 1024,
    ),
)
```

The engine starts lazily on `start()`, `wait_ready()`, or the first operation that requires startup.
Concurrent startup calls share one picker.
`wait_ready()` runs off the event loop.
It waits up to the initial scan timeout.
`rescan()` requests a new full scan.
With `watch=True`, the picker applies later filesystem events to the same index.

Requests can choose values at or below `FffLimits`.
The grep and multi-grep tools bound `limit`, `matches_per_file`, `context_before`, `context_after`, and `timeout_seconds` by the default `FffLimits`.
The tool schema shows each bound as its maximum, and a model value above it fails tool argument validation.
The engine request models have no such bound, so an application can set higher `FffLimits`.
A request above an engine ceiling raises `FffLimitError` before search.
Cancelling an awaiting grep signals the native abort state.
Cancelling a readiness wait leaves the shared index running.

FFF uses the canonical workspace root and relative model-facing paths for workspace files.
A relative `constraints.include` path or glob starts at the workspace root.
A folder path includes all files below it, and several include paths select the files of each path.
A `*` also matches `/`, so `*.py` matches at each depth.
A plain name such as `key.txt` matches only at the root, and `**/key.txt` matches at each depth.
A search never returns a file outside the include paths, also when nothing matches in them.
`find_files`, `grep`, and `multi_grep` also accept absolute `constraints.include` paths.
An absolute path inside the workspace root uses the index.
An absolute file, folder, or glob outside the root is searched directly, after the workspace results, with absolute result paths.
`grep` and `multi_grep` match outside files with plain or regex matching.
`find_files` builds a temporary index of an outside folder for each call.
It does not search the file system root or the home folder.
Exclude paths and `git_status` apply only to workspace files.
An exclude path outside the root raises `FffQueryError`, and a missing outside path raises `FffPathError`.
The index applies repository ignore rules.
It does not traverse symlinks outside the root.
It excludes ignored, binary, and oversized content from the searchable universe.

### Keep the index current

A session FFF engine compares the workspace revision before each query.
`FffConfig.refresh` selects how the engine reacts to a changed revision:

- `watch` is the default. The engine does not rescan the workspace.
- `rescan` starts one full rescan for each changed revision and waits for it. `watch=False` always uses `rescan`.

In `watch` mode, the session FFF engine subscribes to the session change events:

- The engine applies the paths of `create`, `update`, `delete`, and `move` events to the index before the next query.
- A query after a native edit therefore finds the edit without a rescan.
- When the index rejects a path, for example because it is full, the engine starts one full rescan.
- A new path joins the index only when the scan rules admit it. In a directory without Git, the index does not apply the built-in directory exclusions of the scan, for example `node_modules`.

A command does not report the files that it changed.
After an `invalidate` event or a revision change without an event, the next query waits for the file watcher:

1. It waits until `command_settle_seconds` have passed since the change.
2. It then waits until the index is not scanning.

`search_timeout_seconds` limits the complete wait.
A change outside Ovid can stay invisible for the watcher delay.
The watcher collects events in windows of 100 ms.

## Keep exact glob with FFF

FFF does not implement exact glob discovery. Request the shared workspace search provider when the same capability should
also contribute `glob`:

```python
from ovid_native.fff import FffCapability


capability = FffCapability(include_glob=True)
```

The resulting tool set contains `glob`, `find_files`, `grep`, and `multi_grep`.
The FFF `glob` tool has the ID `ovid_native.fff.glob`.
This `glob` tool belongs to the deferred capability.
Thus the model must load `ovid_native.fff` before it can see or call `glob`.
The `glob` tool declares `ToolEffect(kind='read', replay='safe')`.

`SearchCapability` also uses the wire names `glob` and `grep`.
To use both capabilities in one agent, give the FFF tools other wire names:

```python
from ovid_native.fff import FffCapability
from ovid_native.search import SearchCapability


capabilities = (
    SearchCapability(),
    FffCapability(include_glob=True, wire_names={'grep': 'fff_grep', 'glob': 'fff_glob'}),
)
```

The FFF instructions then tell the model to use `fff_grep` and `fff_glob`.
Both capabilities resolve the same named workspace.

## Select a startup fallback

Choose the backend before constructing the agent when FFF startup should fall back to native search:

```python
from ovid_native.fff import select_fff_search_backend


capability = await select_fff_search_backend(workspace=workspace)
```

Successful startup returns `FffCapability` with native `glob`.
All tools of this capability, `glob` included, stay hidden until the model loads `ovid_native.fff`.
An FFF startup failure or readiness timeout returns `SearchCapability`.
The selection remains fixed for the agent lifetime.
The workspace retains lifecycle ownership.
Search failures after successful selection remain visible.
They do not switch the tool schema.