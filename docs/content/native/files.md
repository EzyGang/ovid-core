# Safe workspace files

`ovid_native.files` provides bounded UTF-8 reads, directory listings, complete-file writes, and observation-authorized edits.
Files use the same `NativeWorkspaceSession` as native search, FFF, and AST operations.

Installation does not activate file access.
Applications must bind a workspace service and add `WorkspaceFilesCapability` explicitly.
The capability has no `read` tool. It registers the `file` scheme handler of the Ovid Core `read` tool.
Add `ReadCapability` to read workspace files. Without it, the agent has no `read` tool.
`WorkspaceFilesCapability(defer_loading=True)` hides the file tools and the `file` scheme until the model calls `load_capability` with the ID `ovid_native.files`.

## Activate the files capability

```python
from pathlib import Path

from ovid_core.agents import AgentDefinition
from ovid_core.read import ReadCapability
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from ovid_core.tools import ToolApproval
from ovid_native.files import EditMode, WorkspaceFilesCapability
from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding


workspace = NativeWorkspaceSession(
    root=Path('/workspace/project'),
    edit_mode=EditMode.HASHLINE,
)

definition = AgentDefinition[AppDependencies, str](
    model=ModelRef(name='primary'),
    deps_type=AppDependencies,
    output_type=str,
    services=AgentServices((create_workspace_binding(workspace),)),
    capabilities=(WorkspaceFilesCapability(), ReadCapability()),
    tool_approval=ToolApproval(required=False),
)
```

The two capabilities contribute:

| Tool | Source | Default approval | Effect | Purpose |
| --- | --- | --- | --- | --- |
| `read` | `ReadCapability` | Not required | `read`, `safe` | Read bounded text lines or one workspace directory tree |
| `write` | `WorkspaceFilesCapability` | Required | `workspace_write`, `unsafe` | Create a file or overwrite a complete existing file |
| `edit` | `WorkspaceFilesCapability` | Required | `workspace_write`, `unsafe` | Apply the current edit mode |

The Effect column shows the `ToolEffect` of each tool.
The four built-in `edit` tools (`ovid_native.files.edit.replace`, `ovid_native.files.edit.patch`, `ovid_native.files.edit.apply_patch`, and `ovid_native.files.edit.hashline`) all declare `workspace_write` and `unsafe`.
[Declaring tool effects](../api/extensions.md#declaring-tool-effects) explains the values.
The `edit` tool comes from the dynamic toolset `ovid_native.files.edit_mode`.
Its `AgentToolsetDescriptor.approval` declares the same approval as the `edit` tools, so an application can show it before the run starts.

The table shows the default wire names.
The `write` tool ID is `ovid_native.files.write`.
The `wire_names` and `descriptions` keys are `write`, `edit.hashline`, `edit.replace`, `edit.patch`, and `edit.apply_patch`.
The default instructions name the default wire names, so set `instructions` when you rename a tool.
Refer to [Tool identity and tool text](index.md#tool-identity-and-tool-text).

Approval is an application tool-call policy.
The example overrides the tool defaults.
It removes the approval pause for all Ovid tools in this agent.
Omit `tool_approval` to keep the defaults in the table.
A `write` or `edit` call then pauses the run, and `OvidAgent.run` returns a `DeferredRunResult`.
The application approves or denies each call in a resume run, as [Deferred runs](../api/agents.md#deferred-runs) shows.
An approved call runs once, with `ToolExecutionContext.approved=True`.
Path policy, observation checks, validation, timeouts, and cancellation always apply.

All built-in and custom modes use the wire name `edit` by default.
The `wire_names` field of `WorkspaceFilesCapability` can rename a built-in mode.
Hashline and apply-patch take their patch as text input.
They always accept the JSON `{ "input": "..." }` form.
The `edit` tool description states the Hashline or patch syntax.
No grammar goes to the model.
The Hashline grammar is kept only in `ToolDefinition.metadata['ovid_grammar']`, and no provider adapter reads it.
Each model step captures the schema, grammar, description, and source rendering.

## Give an agent read access only

`WorkspaceFileReadsCapability` registers the `file` scheme handler and nothing else.
Use it for an agent that must not change a file, for example a child agent that answers questions about the code:

```python
from ovid_core.read import ReadCapability
from ovid_native.files import WorkspaceFileReadsCapability
from ovid_native.search import SearchCapability


capabilities = (ReadCapability(), WorkspaceFileReadsCapability(), SearchCapability())
```

It is a class of its own and not an option of `WorkspaceFilesCapability`.
Thus no wrong argument, also not in a configuration file, can add a tool that writes.
Its ID and its serialization name are `ovid_native.file_reads`.
Do not add both capabilities to one agent, because both register the `file` scheme.

The capability limits only the file tools.
A shell tool or another tool of the same agent can still change files.
The `read` tool can read each file that the user account can read, also outside the workspace root.

`WorkspaceFileReadsCapability(only_workspace=True)` limits the `read` tool to the workspace.
Use it when other people talk to the agent, for example over HTTP.
A path outside the root gives an error, and also a symbolic link in the workspace that leads out of it.
`SearchCapability` always stays in the workspace.

## Read and observe source

```python
from ovid_native.files import ReadLineRange, WorkspaceFileReadRequest


result = await workspace.files.read_file(
    WorkspaceFileReadRequest(
        path='src/service.py',
        ranges=(ReadLineRange(start=40, end=60),),
    )
)
print(result.render())
```

Editable output uses one canonical representation:

```text
[src/service.py#A1B2]
40:7A|def load_user(user_id):
41:0D|    return repository.load(user_id)
```

The unguessable four-hex tag identifies one retained observation for this session and path.
Each two-hex line hash is a compact locator.
Authorization also checks the retained full digest for every referenced line.
The ledger retains no historical source snapshot.
An evicted tag cannot authorize an edit again.
An edit with an evicted tag gets a `HashlineRejected` result with the current rows and tag.

Empty ranges request a bounded full-file presentation.
You can request several non-overlapping ranges together.
`max_rendered_bytes` bounds the rendered lines of one read.
Each line costs its UTF-8 bytes, its `N:HH|` prefix, and one line break.
The read stops before the first line that does not fit, and the observation receipt covers only the returned lines.
Directory reads use `WorkspaceDirectoryReadRequest` and support depth one or two.
Reads reject these inputs:

- URLs, archives, and SSH paths
- binary content and invalid UTF-8
- relative paths with `..` that leave the workspace root
- descendant symlink traversal

Direct workspace provider calls raise typed exceptions, and cancellation propagates.

Accepted `.` components and both path separators use one normalized `/`-separated identity.
The ledger, result, event, and conflict use this identity.

Read, write, edit, Hashline `MV`, replace, and apply-patch accept absolute paths outside the workspace root.
These paths use the same rules as workspace paths.
The identity of an outside path is its lexically normalized absolute path with `/` separators.
Ovid Native does not resolve symlinks in this identity.
Thus `/tmp/x` and `/private/tmp/x` are two paths, and an edit of each path needs its own read.
A directory read names entries outside the root by their absolute paths.
A change outside the root publishes no change event.
A move across the root publishes `delete` or `create` for the workspace side only.
Native grep, glob, and AST search keep the workspace scope.
FFF `find_files`, `grep`, and `multi_grep` also search outside paths.
Refer to [FFF](fff.md).
The extension capsule ABI accepts workspace-relative paths only.

Large files remain bounded.
A file above `max_observation_file_bytes` cannot produce an authorizing observation.
Therefore, the file cannot authorize an edit. A `write` can still overwrite it.

## Read through the read tool

The `file` scheme handler `ovid_native.files` serves plain paths and `file://` URLs for the Ovid Core `read` tool.
The router gives the handler the path without `file://`, so `file://src/app.py:1-10` and `src/app.py:1-10` give the same result.
The handler declares `selectors='opaque'`.
Thus the router does not change the selector, and the handler parses it:

| Selector | Lines |
| --- | --- |
| `:N` or `:N-` | The lines from line `N`. An open range shows at most 300 lines. |
| `:N-M` | Lines `N` to `M`. |
| `:N+K` | `K` lines from line `N`. |
| `:N-M,P-Q` | Several ranges. Overlapping ranges merge, in line order. An open range before another range shows at most 300 lines. |

Semicolons separate targets, for example `src/a.py:1-20; src/b.py`.
One call reads at most 32 targets and 3,000 lines.
A path to a directory gives a tree of its direct entries.
The `offset` and `limit` arguments of the `read` tool give one line range.
A path with a selector and an `offset` or a `limit` gives diagnostic text.

A text or directory read is a complete presentation (`framed=False`).
Thus the result text is the native text only, without the header of the `read` tool:

```text
[src/app.py#7C1D]
1:4F|import sys
2:A0|
[Read limit reached. Continue with src/app.py:3-80]
```

The handler names its own continuation, so the `read` tool adds no next-window call.
The handler keeps the text within the `output_chars` limit of `ReadCapability`:

- It gives each target an equal share of `output_chars`.
- It keeps room in each share for the `[path#TAG]` line and the notices.
- It reads the file with the rest of the share as `max_rendered_bytes`.
- It shortens a directory tree to the rest of the share.

A line that does not fit ends the read with a continuation selector.
The receipt covers only the returned lines, so an edit of a line after the cut fails.
The router does not cut this text again.
A [`run_code` script](../guides/code-mode.md) read of one file gets the plain line text, without the `[path#TAG]` line, line prefixes, or notices.
The `tag` field of the script result holds the tag that `edit` takes.
It is `None` when the file has no editable observation, for example when the file is too large to edit.
A path, selector, or workspace read error then fails the script call with a `ResourceReadError`.

The handler returns expected path, selector, and workspace read errors as diagnostic text in a successful result.
Each requested target has its own diagnostic text, thus one bad target does not hide the other targets.
A read of several targets ends with `[N of M targets failed]` when at least one target failed.
A file that is too large to edit has the notice `[Not editable: N bytes exceeds the LIMIT-byte edit limit]` after its lines.
The `resource` field of the result metadata holds the full structured result of each target, for user interfaces.
Its `observations` list holds the receipt of each editable file that the result rendered.
Ovid Core never sends `metadata` to the model.
By default, a different failure of a native tool does not stop the run.
Ovid Core returns the failure to the model as a `failed` tool result that contains the exception type and text.
Refer to [Tool failure results](../api/extensions.md#tool-failure-results) for the full rules.

### Content formats

A [format handler](../guides/read-resources.md#format-handlers) can render a workspace file, for example a PDF.
The router selects a format handler by the file extension, or by the head bytes when a handler detects content.
When no format handler claims the file, the handler reads the file as text.
Thus a text file keeps the text path, and a binary file without a format handler gives diagnostic text.

The format handler receives the bytes from `WorkspaceFilesProvider.read_bytes(WorkspaceBytesReadRequest(...))`:

- The byte read uses the same path containment as a text read.
- A complete read rejects a file over `max_bytes` with `WorkspaceLimitError` before it reads the file. The handler uses the `input_bytes` limit of `ReadCapability`.
- A `prefix=True` read returns at most the first `max_bytes` bytes. The router reads only these head bytes to detect the content.
- A byte read records no observation.

A format read keeps the header of the `read` tool, because the format handler gives a framed resource.
A format result is immutable and has no observation receipt.
Thus a `read` of a format file never authorizes an edit, and a later edit of the file fails.

## Create or replace a complete file

```python
from ovid_native.files import WorkspaceWriteRequest


created = await workspace.files.write_file(
    WorkspaceWriteRequest(path='src/generated.py', content='value = 1\n')
)
assert created.changes[0].operation == 'create'

updated = await workspace.files.write_file(
    WorkspaceWriteRequest(path='src/generated.py', content='value = 2\n')
)
assert updated.changes[0].operation == 'update'
```

`write_file` creates a file or overwrites the complete existing file.
It needs no tag and no earlier read.

**Warning:** A `write` can overwrite content that nobody read, for example a change that the user made after the last read.
Use `edit` to change a part of a file.

A new file uses the line endings of the content.
`write_file` makes missing parent folders when `EditPolicy.create_parent_directories` is `True`, which is the default.

An existing file keeps its permissions.
An existing text file also keeps its byte order mark and the line ending of each line that the content keeps.
A new line gets the line ending of the line that it replaces, or of its neighbor.
An existing file without a line break gets the line endings of the content.

`write_file` also overwrites a file that is not UTF-8 text or that is larger than `max_observation_file_bytes`.
It does not load the old text of such a file.
Thus the file keeps only its permissions, and `before_sha256` of the change is `None`.

A path to a directory or to another item that is not a regular file raises `WorkspacePathError`, and nothing changes.
The write uses a temporary file in the same directory.
It makes an atomic commit for that file.
The result gives a new tag that authorizes an `edit` of the returned lines.

The model-facing `write` tool takes only the `path` and `content` of a `WorkspaceWriteRequest`.
Its result text ends with `Created PATH.` for a new file or `Overwrote the existing file PATH.` for an existing file.
A script call of `write` returns the [script result of an edit](#edit-from-a-script).

### Secret labels

The [redactor](../api/agents.md#secret-redaction) of the agent shows a label such as `[secret: OPENAI_API_KEY]` to the model in place of a secret value.
A model that writes the label back to the file would remove the value.

The tools `write` and `edit` refuse a new text with a label of a secret that the redactor knows.
They raise `WorkspaceWriteError`, and nothing changes. The error names the label, and it tells the model to edit only other lines.
A label that the file contains already is permitted. A label that belongs to no secret of the redactor is permitted too.

An edit of other lines keeps the bytes of the secret, because each edit uses the file on the disk and not the text of the model.
Direct calls of `workspace.files` have no redactor, so they do not do this check. An edit tool of an `EditModeProvider` and a shell command do not do it either.

## Select an edit mode

Each edit mode keeps the line ending of each line that the edit does not change, also in a file with different line endings.
A changed line gets the line ending of the line that it replaces. An added line gets the line ending of its neighbor.

### Replace

```python
from ovid_native.files import ReplaceEditRequest


result = await workspace.files.replace(
    ReplaceEditRequest(
        path='src/service.py',
        old_string='return old_value',
        new_string='return new_value',
    )
)
```

Replace requires one exact match unless `replace_all=True`.
Policy disables fuzzy recovery by default.
When enabled, fuzzy recovery requires one candidate at or above the configured threshold.
A line break at the end of `old_string` ends its last line. It does not add a line to the search.
The operation must have rendered every intersecting source line.
Each line must remain unchanged.

### Structured patch

```python
from ovid_native.files import PatchEditEntry, PatchEditRequest


result = await workspace.files.patch(
    PatchEditRequest(
        path='src/service.py',
        edits=(
            PatchEditEntry(
                operation='update',
                diff='@@\n-return old_value\n+return new_value',
            ),
        ),
    )
)
```

Structured patches support create, update, delete, and move operations.
An update with `destination` performs a move.
Every hunk needs one change and unique context.
Delete and move require a complete observation.

### Apply patch

```python
from ovid_native.files import ApplyPatchEditRequest


result = await workspace.files.apply_patch(
    ApplyPatchEditRequest(
        input='''*** Begin Patch
*** Update File: src/service.py
@@
-return old_value
+return new_value
*** Add File: src/generated.py
+value = 1
*** End Patch'''
    )
)
```

Apply-patch supports multi-file add, update, delete, and move envelopes.
A patch has a 4 MiB limit and a 256-operation limit.
The engine checks every path, observation, and hunk before the first commit.
It then commits in authored order.
A later failure raises `WorkspacePartialCommitError` with landed and pending paths.
The same error reports an update whose move fails, because the file then has its new content under the old path.
Apply-patch does not claim multi-file atomicity.

### Hashline

Hashline edits exact source rendered by `read`, native grep, AST grep, FFF grep, or a successful previous edit:

```text
*** Begin Patch
[src/service.py#A1B2]
PUT 40:7A.=41:0D:
+def load_user(user_id):
+    return repository.fetch(user_id)
*** End Patch
```

Locators support these forms:

- inclusive ranges with `N:HH.=M:HH`
- syntax blocks with `N:HH*`
- gaps with `<N:HH` and `>N:HH`
- block-end gaps with `>N:HH*`
- file boundaries with `<^` and `>$`

An anchor can be `N` without `:HH` when the section tag names the current file content.
With another tag, the rejection gives each statement with its current hashes, the current rows, and the current tag.

`CUT` captures source in an anonymous or named register.
A later `PUT` can paste the source across sections.
`REM` deletes the section path.
`MV` moves its final edited source to a destination that does not exist.
Both directives require a complete observation with a current normalized digest.

Hashline parses and checks the complete request before writing.
It rejects unseen, changed, shifted, missing, duplicate, overlapping, or ambiguous locators.
It does not relocate a locator.
A concurrent change can coexist when it occurs outside every referenced line.
The referenced line numbers and retained full digests must still match.

The input can have one or more `*** Begin Patch` and `*** End Patch` envelopes, or no envelope.
One envelope can hold the sections of several files.
Blank lines before and after envelopes and sections are allowed.
A header path can contain an unescaped `]`.
A header path also accepts the escapes `\[`, `\]`, and `\\`.
Every parse failure raises `WorkspacePatchError`.
A parse error gives the line, the column, the expected tokens, and the first 120 characters of that input line.
A `PUT` that ends with a colon and has no body rows names the statement and tells you to use `CUT` to delete lines.
An overlap error names the two overlapping statements and their line ranges.

Some tag errors return a `HashlineRejected` rejection, not an exception:

- a tag that the session did not issue, with the message "this session did not issue PATH#TAG"
- a tag issued for another path, with the message "PATH#TAG was issued for OTHER, not for PATH"
- an evicted tag

The rejection contains the current rows and the current tag of the file.
These rows and this tag authorize a resend without another read.

Remove and move also bind the file identity during the check.
They stage the exact source in its directory.
They never delete a path that another actor swapped after the check.
Hashline never creates a missing path.
Use `write` to create a file.

Successful Hashline output contains bounded fresh line locators.
These returned lines can authorize the next edit without another read.

The output of every edit mode has these sections, in this order:

1. The rendered source of each edited file that the result can show.
2. One line that lists each change without rendered source, as `OPERATION: PATH` or `OPERATION: PATH -> DESTINATION`, separated by commas.
3. `[Fuzzy match applied with confidence 0.97. Check the edited lines]` when a fuzzy replace applied the edit, with the confidence to two decimals.
4. `[Commit incomplete: only the changes shown were written. Reread the files before you retry]` when the commit did not finish.

The tool result `metadata` still holds the full structured edit result, for user interfaces.
This includes each change, the generations, the matching strategy, and the source presentation.
Each item of `changes` has a `diff` with the counts `removed_lines` and `added_lines`, and with the changed `rows`.
A row has its `kind`, which is `removed` or `added`, its `line_number` and its `text`.
The rows stop at 200 rows or 16 KiB of text, and the counts include the rows above these limits.
`diff` is `None` when the old file is not readable text, or when a custom files provider gives no diff.
The `observations` list holds the receipt of each rendered post-edit source.
Ovid Core never sends `metadata` to the model.

### Edit from a script

A [`run_code` script](../guides/code-mode.md) call of `edit` or `write` returns an `EditScriptResult`, not rendered source:

| Field | Meaning |
| --- | --- |
| `files` | One entry for each changed file. |
| `commit_complete` | `False` when only the changes in `files` were written. |
| `fuzzy_confidence` | The confidence of a fuzzy match. It is `None` when the old text matched exactly. |

Each entry in `files` has these fields:

| Field | Meaning |
| --- | --- |
| `operation` | `create`, `update`, `delete`, or `move`. |
| `path` | The path before the change. |
| `destination` | The new path after a move, or `None`. |
| `tag` | The new tag for the next `edit` of the file. It is `None` after a delete, or when the file is too large to edit. |
| `lines` | The lines around the change, each with `line_number` and `text`. The next edit can change these lines. |

The `metadata` of a script call also lists the changed files under `changed_paths`.
For a move, the list has the destination.
These tools require approval by default, and a script can call them only when the application turns the approval off.

### List the paths of a call

Each file tool tells a [permission policy](../guides/control-permissions.md) which paths its call reads, writes or searches.
For a check of your own, `list_written_paths(arguments)` from `ovid_native.files.written_paths` reads the raw arguments of a `write` or `edit` call in each edit mode.
It returns each path that the call can create, change, move or delete, as the call spells it.
The result can have paths of a call that the tool rejects, but it never omits a path that the tool writes.
`None` means that the call does not show its paths, so a rule must not treat it as a call without paths.

### List the files of a conversation

A summary of a long conversation can lose the names of the files.
`collect_file_use(messages)` finds them again in the tool calls and their results:

```python
from ovid_core.compaction import CompactionCapability
from ovid_native.files.file_use import collect_file_use


use = collect_file_use(result.messages)
print(use.read_paths, use.changed_paths, use.resource_urls)

compaction = CompactionCapability(
    trigger_ratio=0.8,
    summary_augmenters=(lambda messages: collect_file_use(messages).render(),),
)
```

`FileUse` has three sorted tuples:

- `read_paths` contains the files and folders that a read tool returned.
- `changed_paths` contains the files that a tool created, changed, moved or deleted. A move gives both paths.
- `resource_urls` contains the other resources that a read tool returned, for example `https://example.com`.

`render()` returns the lists as text for a model, with the tags `<read-files>`, `<read-resources>`, and `<modified-files>`.
A file that the agent read and changed is only in the last list.

Two arguments name the tools, as the model sees them.
Set them when you use `wire_names`, or when your own tool takes the same arguments:

| Argument | Default |
| --- | --- |
| `read_tools` | `read` |
| `change_tools` | `write`, `edit`, `ast_edit_apply` |

These rules apply:

- A failed call does not count. A call without a result counts with the paths of its arguments, because it can have changed the file.
- Each tool can report its changes as a list of paths in the metadata key `changed_paths`. The function finds them for every tool name.
- The changes of a [`run_code` script](../guides/code-mode.md) count, also when the script failed later. Files that only a script read are not in `read_paths`, because the model did not see them.
- The function knows only the files that a redirect of a shell command changed, and not the files that its programs changed.

## Change mode and policy live

```python
workspace.edit_mode.set(EditMode.REPLACE)
workspace.edit_policy.update(
    allow_fuzzy_replace=True,
    fuzzy_replace_threshold=0.95,
)
```

The next model step receives the new edit schema and description.
The application does not need to rebuild the agent.
An advertised call keeps these captured values:

- the edit mode and its generation
- the `EditPolicy` and its generation
- the `WorkspacePolicy` and its generation

Each result reports the edit-mode generation and the `WorkspacePolicy` generation.

`EditPolicy` controls fuzzy replace and parent directory creation.
Give an initial value with the `edit_policy` argument of `NativeWorkspaceSession` or `WorkspaceSessionBuilder`.
`WorkspacePolicy` bounds read bytes and observation file bytes.
It also bounds retained observation entries and retained store bytes.
Give an initial value with the `policy` argument.

Policy and mode state belong to the shared workspace session.
Therefore, every bound consumer sees the same current generation.
A session without the `files` operation has no edit mode and no edit policy.
In that session, `edit_mode` and `edit_policy` raise `WorkspaceOperationUnavailableError`.

## Mutation safety and results

An edit of an existing file requires compatible evidence from the same workspace session and path.
The operation must have rendered every changed or removed line.
Each line must still match its retained full digest.
Gap insertion requires an unchanged adjacent rendered line.

Delete and move require complete source coverage.
A complete-file `write` requires no evidence.
Exact current lines from all workspace content tools share the same ledger.
These lines can authorize Hashline.
The following values cannot authorize edits:

- path-only glob and FFF find results
- approximate FFF matches
- truncated lines
- stale results

Every successful mutation:

- uses the workspace write coordinator
- increments the workspace revision and affected file generation
- publishes one `WorkspaceChangeEvent` per changed path
- returns typed `WorkspaceFileChange` values
- renders bounded final source in `post_edit_sources`
- authorizes only those final lines actually returned

A file mutation publishes the `create`, `update`, `delete`, or `move` operation.
A command publishes the `invalidate` operation for its working directory.
Refer to [Report workspace changes](command.md#report-workspace-changes).

## Recover interrupted edits

A Hashline or patch edit can change several files.
A lost process can stop the edit after some files changed.
Give the session a state directory to make these edits recoverable.

```python
workspace = NativeWorkspaceSession(
    root=Path('/workspace/project'),
    state_dir=Path('/home/user/.ovid/workspaces/<root-digest>'),
)
reports = await workspace.recover()
```

The first journalled edit creates the state directory with `blobs/` and `mutations/`.
Without `state_dir`, the session does not journal edits, and `recover()` returns an empty tuple.
`WorkspaceSessionBuilder.create_native()` takes the same argument.
Command process records use `processes/` in the same state directory. See [Reap orphaned processes](command.md#reap-orphaned-processes).

Before the first file changes, each Hashline and patch edit does these steps:

1. It writes the bytes of each changed file to `blobs/<sha256>`. Edits share a blob when the bytes are equal.
2. It writes one record to `mutations/<id>.record`. For each file, the record keeps the path, operation, destination, and the normalized digests before and after the edit.
3. It syncs each new blob and the record to disk.

After each file changes, the edit appends one progress line to the record without a sync.
Recovery uses the file digests, not the progress lines.
When the edit ends, it deletes the record and each blob that no other record names.
An edit that fails in a live process also deletes its record.
`WorkspacePartialCommitError` then reports the changed and pending paths.

A Hashline remove or move that fails puts the original back at its path, also on a disk without hard links, for example exFAT.
When another file took the path in the meantime, the original stays in its `.ovid-hashline-*` folder.
The pending entry of the error then names this place, for example `src/a.py (the file is now src/.ovid-hashline-1/source)`.

Call `recover()` once when the workspace opens, before the first edit.
It takes the exclusive workspace write lock, thus no live edit can run.
For each file of each leftover record, recovery applies the first rule that matches:

- A Hashline remove or move left the original in a `.ovid-hashline-*` folder, and the path is empty: recovery moves the original back.
- The file has the digest from before the edit: the edit did not change the file, and recovery does nothing.
- The file has the digest from after the edit: recovery writes the pre-image back. For a created file, recovery deletes the file.
- The file has other content: this is a conflict, and recovery does not change the file.

Then recovery deletes the record, its blobs, and the `.ovid-hashline-*` folders that the record names.
It does not touch other `.ovid-hashline-*` folders.
No record stays after a conflict, thus a later open does not report the same conflict again.

`recover()` returns one `WorkspaceRecoveryReport` for each leftover record:

- `mutation_id`: the ID of the record
- `restored`: the paths that recovery returned to their pre-images
- `conflicts`: the paths that changed after the crash and that recovery did not change

The report contains paths only.
It never contains file content.

The journal has these limits:

- Recovery never rolls back an external change. The user must resolve each conflict.
- The journal covers Hashline and patch edits only. Complete-file writes, replace edits, and AST rewrites are not journalled.
- Shell commands are not journalled.
- Each edit writes at most one blob for each changed file. It syncs each new blob and the record once.

## Restore observations after a restart

The observation ledger is in memory.
A new workspace session starts with an empty ledger.
Thus, after a restart, an old `[path#TAG]` anchor gets a `HashlineRejected` rejection with the current rows and tag.
`read`, `grep`, FFF `grep`, `multi_grep`, `ast_grep`, and edit results keep their receipts in the tool result `metadata`.
The key is `observations`, and it holds a list of objects with these fields:

- `path`: the normalized workspace path
- `tag`: the four-hex tag
- `content_sha256`: the full SHA-256 digest of the normalized file
- `visible_ranges`: the inclusive line ranges that the result rendered
- `complete_presentation`: `True` when the receipt covered the full file

Source tools write this key in the Hashline and the plain presentations.
A `read` result keeps the key in the `resource` field of its metadata.

```python
from ovid_native.files.rehydration import collect_receipts_from_tool_results

requests = collect_receipts_from_tool_results(part.metadata for part in tool_returns)
report = await workspace.observations.rehydrate(requests)
```

Give the metadata values in transcript order.
`collect_receipts_from_tool_results` reads plain JSON and ignores values without a valid `observations` list.
For a `read` result, it reads the list in the `resource` field.
For a result that was stored before tool metadata moved out of the content, the caller gives the `metadata` object from the stored envelope.

`build_observation_rehydration(workspace)` from the same module does these steps for an agent.
It returns a `HistoryProcessorCapability` that reads the history of each conversation once, before the first model request.
It also reads the stored envelope, and it never changes the messages.
Build one capability for each workspace session.

`rehydrate` processes the newest requests first.
For each request, it reads the file under the normal path and read policy.
It records the receipt only when the current digest is equal to `content_sha256`.
It authorizes only the lines in `visible_ranges`.
A complete presentation stays complete only when these lines cover the full file.

`WorkspaceRehydrationReport` has three counts:

- `restored`: requests that the ledger now authorizes
- `stale`: requests for a changed, missing, or unreadable file, or for a line that the file no longer has
- `skipped`: requests that the ledger cannot keep without an eviction

Processing stops at the first skipped request, and all older requests are also skipped.
A stale request records nothing, thus an edit with its anchor still fails.
Hashline named registers stay in process memory, and `rehydrate` does not restore them.

## Custom providers and plugins

`WorkspaceSessionBuilder` accepts Ovid-owned provider protocols for each workspace operation.
A rootless session exposes only the supplied operations.
It requires an observation store when the application selects files.
Plugin installation does not activate a provider.
Custom files providers return normalized lines and exact file-format metadata.
The metadata covers the BOM, line endings, and terminal newline.

Observation validation uses this metadata to reconstruct the identified bytes.
Native search, AST, and FFF can use a provider's absolute read-only `WorkspaceView`.
FFF retains one view for the index lifetime.
Content results include its revision.

A custom files provider also implements `read_bytes(WorkspaceBytesReadRequest)`, which [Content formats](#content-formats) describes.
`WORKSPACE_SERVICE_KEY.api_version` is `10`. [Versioning](extend.md#versioning) describes when it changes.

FFF rejects later calls after the provider revision changes.
View-backed AST proposals revalidate the revision and current files.
They commit through the files provider and do not write the materialized view.

Plugins register provider, configurator, and capability factories through `ScopedPluginRegistrar`.
`PluginHost.activate()` commits them into `PluginHost.registrar`.
Applications then select the namespaced IDs from that registrar.
`activate_workspace_services()` consumes the selected `PluginServiceFactories`.
A provider returns `create_workspace_builder_binding(builder, provider_id=...)`.
Configurators obtain that unfrozen builder through `require_workspace_builder()`.
The adapter builds each session after all selected configurators run.

It publishes validated workspace bindings in deterministic order.
`ActivatedWorkspaceServices.close()` closes owned sessions in reverse order.
Invalid selections fail before activation.
This includes duplicate, empty, unknown, replacement, and incompatible selections.

Custom edit modes use globally namespaced IDs.
They declare required workspace operations.
`EditModeProvider.bind()` returns the complete tool definition and behavior.

```python
selected = registrar.select_service_factories(
    providers=('example.workspace',),
    configurators=('example.workspace.configure',),
)
activated = await activate_workspace_services(
    selected,
    context=PluginActivationContext(services=base_services),
    configs={'example.workspace': {'root': '/workspace/project'}},
)
workspace = activated.services.resolve(create_workspace_ref())
```

Close the owning workspace when the application is finished:

```python
await workspace.close()
```

Closed sessions reject new operations.
Observation tags belong to one session.
They cannot authorize another session, even when both sessions use the same root.
