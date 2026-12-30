# AST search and rewrites

`ovid_native.ast` embeds ast-grep for syntax-aware search and staged structural rewrites. Patterns match parsed syntax, so source text inside comments and strings does not satisfy code patterns.

## Agent tools

By default, `AstCapability` is a deferred capability with the ID `ovid_native.ast`.
The model cannot see or call the AST tools at the start of a run.
The model must first call the `load_capability` tool with the ID `ovid_native.ast`.
Pydantic AI refuses an earlier call and tells the model to load the capability.
`AstCapability(defer_loading=False)` makes the three tools ready at the start of a run.

After the load, `AstCapability` contributes three tools:

| Tool | Access | Effect | Purpose |
| --- | --- | --- | --- |
| `ast_grep` | Read | `read`, `safe` | Search syntax trees and return typed matches, captures, counts, and issues |
| `ast_edit_preview` | Read | `read`, `safe` | Compute exact changes and store an expiring proposal without writing files |
| `ast_edit_apply` | Approval required | `workspace_write`, `unsafe` | Apply one stored proposal after content-hash validation |

The table shows the default wire names.
The tool IDs are `ovid_native.ast.grep`, `ovid_native.ast.edit_preview`, and `ovid_native.ast.edit_apply`.
The `wire_names` and `descriptions` keys are `grep`, `edit_preview`, and `edit_apply`.
The default instructions name the default wire names, so set `instructions` when you rename a tool.
Refer to [Tool identity and tool text](index.md#tool-identity-and-tool-text).

The Effect column shows the `ToolEffect` of each tool.
[Declaring tool effects](../api/extensions.md#declaring-tool-effects) explains the values.

`ast_edit_apply` accepts only a proposal ID. Pattern, replacement, and path selection stay fixed after preview.

`AstCapability(workspace='default')` resolves the AST provider from that named `NativeWorkspaceSession` during agent
construction. It does not accept an independently rooted engine.

## Construct an engine

```python
from pathlib import Path

from ovid_native.ast import AstEngine, AstLimits


engine = AstEngine(
    root=Path('/workspace/project'),
    limits=AstLimits(
        max_matches=500,
        max_files=10_000,
        max_file_bytes=4 * 1024 * 1024,
        max_replacements=5_000,
        max_changed_files=1_000,
        proposal_ttl_seconds=600,
        max_pending_proposals=32,
    ),
)
```

The constructor resolves the root once and rejects a missing root or a file. Each engine owns its proposal store, proposal lock, and workspace write lock. Retain the engine for as long as its proposals should remain valid.

## Search syntax

```python
from ovid_native.ast import AstSearchRequest

result = await engine.search(
    AstSearchRequest(
        pattern='print($VALUE)',
        language='python',
    )
)

for match in result.matches:
    print(match.path, match.range.start.line, match.text)
```

Pattern metavariables follow ast-grep syntax:

- `$NAME` captures one node
- `$_` matches one node without binding it
- `$$$ARGS` captures zero or more nodes
- Reusing a metavariable requires identical syntax in each position

Set `language` to apply one language to every selected file. Omit it to infer the language from each file extension. Use `list_supported_ast_languages()` to inspect canonical identifiers, aliases, and extensions.

Strictness accepts `cst`, `smart`, `ast`, `relaxed`, `signature`, and `template`. The default is `smart`.

In Hashline mode, `ast_grep` validates the exact current source lines for each match and capture.
It then renders shared Hashline locators.
These lines can authorize direct edits.
Parse issues and path-only metadata cannot authorize edits.

In Hashline mode, `ast_grep` sends the model the rendered lines and then one notice line for each fact that the lines do not show.
The notices come in this order, and each one appears only when it applies:

- `Matches FIRST-LAST of TOTAL shown: continue with offset=N.` when more matches follow this page.
- `No matches at offset=N (TOTAL in total).` when the page is empty but other matches exist.
- `No matches (N files searched).` when nothing matches.
- `Skipped files with no supported language: N.` when some selected files have no supported language.
- `Issue: PATH: MESSAGE.` for each issue, or `Issue: MESSAGE.` when the issue has no path.

In Hashline mode, the tool result `metadata` holds the full structured result under `result`, for user interfaces.
Ovid Core never sends `metadata` to the model.
In the plain presentation, the model receives the full structured result as JSON content, without notice lines.
In both presentations, `metadata` holds the receipts of the editable lines under `observations`.
Refer to [Restore observations after a restart](files.md#restore-observations-after-a-restart).
A [`run_code` script](../guides/code-mode.md) call of `ast_grep` returns `AstSearchToolContent`, without Hashline tags, notice lines, or `metadata`.
`ast_edit_preview` returns `AstRewritePreviewToolContent` in a script and in a direct call.
`ast_edit_apply` also puts the paths of the changed files under `changed_paths` in the `metadata` of a script call.

## Select workspace files

```python
from ovid_native.ast import AstScanOptions

scan = AstScanOptions(
    paths=('src/**/*.py', 'tests'),
    include_hidden=False,
    respect_gitignore=True,
    exclude_directories=('node_modules',),
)
```

Paths and globs are relative to the configured root.
Scanning rejects absolute paths, parent traversal, and symlink targets outside the root.
It always skips `.git`.
It skips hidden files and the directory names in `exclude_directories`.
The default of `exclude_directories` is `('node_modules',)`.
Each entry is one path component, for example `vendor`.
A selected path that contains an excluded name keeps that name in the scan, for example `node_modules/pkg`.
It never follows directory symlinks.

The scanner removes duplicate candidates and sorts them by root-relative POSIX path.
It parses only regular UTF-8 files.
Typed result fields report unsupported extensions and per-file read or parse failures.

## Preview and apply a rewrite

```python
from ovid_native.ast import (
    AstRewriteApplyRequest,
    AstRewriteOperation,
    AstRewritePreviewRequest,
    AstScanOptions,
)

preview = await engine.preview_rewrite(
    AstRewritePreviewRequest(
        operations=(
            AstRewriteOperation(
                pattern='print($VALUE)',
                replacement='logger.info($VALUE)',
            ),
        ),
        scan=AstScanOptions(paths=('src/**/*.py',)),
        language='python',
    )
)

for change in preview.changes:
    print(change.path, change.before, change.after)

applied = await engine.apply_rewrite(
    AstRewriteApplyRequest(proposal_id=preview.proposal_id)
)
```

Preview evaluates every operation against the same original syntax tree.
It removes identical edits and rejects divergent overlaps.
A preview with no changes stores no proposal.
It returns an empty proposal ID.

Apply removes the proposal before writing and permits one use.
It checks every affected file before the first write.
If any SHA-256 hash changed, apply rejects the complete operation.
Apply replaces each file through a temporary file in the same directory.
The replacement preserves file permissions.
Filesystems do not provide one atomic transaction across multiple paths.

The `ast_edit_preview` tool refuses a replacement with the [label of a secret](files.md#secret-labels), unless the pattern contains the label too.
Use a metavariable to keep a secret value.

Use `list_rewrite_paths(proposal_id)` to get the root-relative path of each file that a pending proposal changes.
It keeps the proposal, and it raises `AstProposalNotFoundError` for an unknown proposal ID.
An application can use the paths to approve or deny `ast_edit_apply` by path.
Use `reject_rewrite(proposal_id)` to discard a proposal before expiration.

## Positions, issues, and errors

Lines and columns are one-based. Columns count Unicode characters. Byte offsets are zero-based UTF-8 offsets, and range ends are exclusive.

Search and preview return `AstIssue` values for parse errors, read errors, unsupported files, and reached limits. Request-wide failures use narrow exceptions:

- `AstConfigurationError`
- `AstPathError`
- `AstLanguageError`
- `AstPatternError`
- `AstLimitError`
- `AstProposalNotFoundError`
- `AstProposalExpiredError`
- `AstProposalStaleError`
- `AstWriteError`

Native filesystem and parsing work runs on worker threads. Cancelling the awaiting task signals cooperative cancellation between files and matches.
