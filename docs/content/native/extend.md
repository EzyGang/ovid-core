# Write your own capability

You can add your own workspace tools to an agent. Your capability uses the same workspace session as the native capabilities. It shares the root, the native handle, the observations and the lifecycle.

## Public modules

Import only from these modules. A module or a name with a leading underscore is private. A private module can change in any release.

| Module | Contents |
| --- | --- |
| `ovid_native.workspace.capability` | `WorkspaceCapability`, the base class for a capability that uses a workspace session, and `WorkspaceToolCapability`, the base class that adds `wire_names`, `descriptions`, and `instructions` |
| `ovid_native.workspace.toolsets` | `WorkspaceTool`, `WorkspaceResultTool`, `WorkspaceSourceTool`, `WorkspaceSourceToolset`, `WorkspaceStepToolset`, `BoundWorkspaceToolset`, `ToolText` and `build_file_page_notices` |
| `ovid_native.execution` | `run_native`, `run_native_translated`, `NativeErrorTranslator` and `NativeCancellation` |
| `ovid_native.workspace.models` | The `WorkspaceSession` protocol and the provider protocols |
| `ovid_native.workspace.operations` | `WorkspaceOperation`, `WORKSPACE_SERVICE_KEY` and `create_workspace_ref` |
| `ovid_native.workspace.extensions` | `WorkspaceExtension`, the protocol for a domain that shares the workspace session, `WorkspaceExtensionFactory`, and `ExtensionWorkspace` and `WorkspaceChangePublisher` for Rust extensions |
| `ovid_native.workspace.evidence` | Source presentation and observation metadata |
| `ovid_native.workspace.service` | `NativeWorkspaceSession`, its `get_extension_workspace_v1()` accessor, and `create_workspace_binding` |
| `ovid_native.workspace.builder` | `WorkspaceSessionBuilder` |
| `ovid_native.snapshots.models` | `RunSnapshot`, and the `SnapshotStore` protocol for [workspace snapshots](snapshots.md) |

## Write a capability

Subclass `WorkspaceCapability`. It is a [`ServiceCapability`](../api/plugins.md#service-capabilities) for the workspace service key. `bind` resolves the session that the `workspace` field names. Implement two methods:

- `_get_required_operations` returns the workspace operations that your tools use. Agent construction fails when the session does not have one of them.
- `_contribute` receives the bound session and returns the tools and the instructions.

Override `_get_required_features` to also require extension IDs. The default returns the values of `_get_required_operations`.

`session.root` is the canonical workspace root. It is `None` for a rootless session.

```python
from dataclasses import dataclass, field

from ovid_core.capabilities.base import CapabilityContributions
from ovid_core.models import BaseModel
from ovid_core.tools.models import ToolResult
from ovid_native.files.models import WorkspaceFileReadRequest
from ovid_native.workspace.capability import WorkspaceCapability
from ovid_native.workspace.models import WorkspaceSession
from ovid_native.workspace.operations import WorkspaceOperation
from ovid_native.workspace.toolsets import WorkspaceResultTool


class LineCountArgs(BaseModel):
    path: str


class LineCount(BaseModel):
    root: str
    lines: int


class LineCountTool(WorkspaceResultTool[None, WorkspaceSession, LineCountArgs, ToolResult]):
    id = 'line_count'
    description = 'Count the lines of a workspace file.'
    args_type = LineCountArgs
    result_type = ToolResult

    async def _build_content(self, arguments: LineCountArgs) -> BaseModel:
        read = await self._provider.files.read_file(WorkspaceFileReadRequest(path=arguments.path))
        return LineCount(root=str(self._provider.root), lines=read.total_lines)


@dataclass(frozen=True, slots=True, kw_only=True)
class LineCountCapability(WorkspaceCapability[None]):
    id: str = field(default='line_count', init=False)
    description: str = field(default='Workspace line counts', init=False)

    def _get_required_operations(self) -> frozenset[WorkspaceOperation]:
        return frozenset((WorkspaceOperation.FILES,))

    def _contribute(self, session: WorkspaceSession) -> CapabilityContributions[None]:
        return CapabilityContributions(tools=(LineCountTool(provider=session),))
```

Add `LineCountCapability()` to `AgentDefinition.capabilities`, next to the binding from `create_workspace_binding(workspace)`.

## Add a workspace extension

A workspace extension adds a domain that uses the same workspace session. Examples are git, language servers and data catalogs. The extension shares the root, the native handle and the lifecycle of the session.

Use this rule to select an approach:

- When a domain must share the workspace session, write a workspace extension.
- When a domain is independent, give it its own service key and subclass [`ServiceCapability`](../api/plugins.md#service-capabilities) from `ovid_core.plugins`.

An extension implements the `WorkspaceExtension` protocol:

- `id` is a globally namespaced ID, for example `acme.git`. It must contain a dot, and it cannot start or end with a dot.
- `close()` releases the resources of the extension.

A `WorkspaceExtensionFactory` receives the session and returns the extension. Register the factory with `WorkspaceSessionBuilder.with_extension(factory)` or with the `extensions` argument of `NativeWorkspaceSession`.

```python
from pathlib import Path

from ovid_native.workspace.builder import WorkspaceSessionBuilder
from ovid_native.workspace.models import WorkspaceSession


class GitService:
    id = 'acme.git'

    def __init__(self, session: WorkspaceSession) -> None:
        self.session = session

    async def close(self) -> None:
        pass


workspace = WorkspaceSessionBuilder.create_native(root=Path('/workspace/project')).with_extension(GitService).build()
git = workspace.get_extension('acme.git', GitService)
```

The session creates the extensions after the native services, in registration order. Session construction fails when:

- an extension ID has no namespace (`WorkspaceConfigurationError`)
- two extensions have the same ID (`WorkspaceConfigurationError`)
- an edit mode provider requires a feature that the session does not have (`WorkspaceConfigurationError`)
- a factory raises an error

When construction fails, the session closes all extensions that it created, in reverse order. This includes the rejected extension. Then it closes the native services and the native handle, and raises the original error. A failure during this cleanup is added to the original error as a note. This cleanup runs `close()` in a separate event loop on a worker thread, because the constructor is synchronous.

`session.features` contains the operation values and the extension IDs. `create_workspace_binding` publishes these features. A capability that requires `acme.git` binds only when the session has that extension. Otherwise, agent construction fails with `AgentServiceCompatibilityError`.

`session.get_extension(id, type_)` returns the extension with that ID:

- An unknown ID raises `WorkspaceOperationUnavailableError`.
- An extension that is not an instance of `type_` raises `WorkspaceConfigurationError`.

An edit mode provider can name extension IDs in `required_operations`, next to `WorkspaceOperation` members.

`close()` closes the extensions in reverse registration order. Then it closes the native services and the native handle. When the `close()` of an extension fails, the session still closes the other extensions and the native handle. Then it raises the first error.

## Write a Rust extension

A Rust extension is a PyO3 extension module that uses the workspace of a native session. It shares these services with the native operations of the session:

- the canonical workspace root
- the exclusive write lock
- the workspace revision and the file generations
- the observation ledger

### Published crates

| Crate | Contents |
| --- | --- |
| `ovid-native-core` | `Workspace`, path containment, scans, the observation ledger, and `WorkControl`. It does not use PyO3. |
| `ovid-native-process` | Process scopes, pseudoterminals, and orphan cleanup |
| `ovid-native-ext` | The capsule ABI and `BorrowedWorkspace`, the safe access to the workspace of a session. It uses PyO3 0.30 with `abi3-py314`. |

A `Workspace` that you open with `ovid-native-core` has its own state. To share the state of a session, use `BorrowedWorkspace`. You can use the path functions of `ovid-native-core`, such as `normalize_relative`, with both.

### Get the workspace

`NativeWorkspaceSession.get_extension_workspace_v1()` returns an `ExtensionWorkspace` with two fields:

- `workspace` is the native workspace value. Give it to your Rust function.
- `changes` is a `WorkspaceChangePublisher` for the change events of the session.

The accessor raises `WorkspaceConfigurationError` for these sessions:

- A rootless session. Its native root is a temporary control directory.
- A session with a provider override. The native handle does not own the state of an overridden operation.

A closed session raises `WorkspaceClosedError`. A session without the `change_events` operation raises `WorkspaceOperationUnavailableError`.

The accessor is not a member of the `WorkspaceSession` protocol, because a custom session has no native capsule. An extension factory receives the protocol type. Check that the session is a `NativeWorkspaceSession` before you call the accessor.

In Rust, give the native workspace value to `BorrowedWorkspace::from_py`. It calls `__ovid_capsule__()` and checks the capsule. An incompatible capsule gives one of these `ExtensionError` values:

- `CapsuleName`, when the capsule is not named `ovid_native.workspace.v1`
- `AbiVersion`, when the table has another ABI version
- `StructSize`, when the table is smaller than the table that the crate knows

In Python, these errors become `TypeError`. A failed capsule entry gives `ExtensionError::Status` with an `OvidStatus`, which becomes `RuntimeError`.

### Write a file

```rust
use std::{fs, path::Path};

use ovid_native_core::normalize_relative;
use ovid_native_ext::BorrowedWorkspace;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
fn write_text(py: Python<'_>, workspace: &Bound<'_, PyAny>, path: &str, text: String) -> PyResult<(String, u64, u64)> {
    let workspace = BorrowedWorkspace::from_py(workspace)?;
    let path = normalize_relative(path).map_err(|error| PyValueError::new_err(error.to_string()))?;
    py.detach(move || {
        let _lock = workspace.acquire_write_lock()?;
        fs::write(Path::new(workspace.get_root()?).join(&path), text)?;
        let change = workspace.mark_file_changed(&path)?;
        Ok((path, change.generation, change.revision))
    })
}
```

Use these rules for a write:

1. Release the Python lock with `Python::detach` before you call `acquire_write_lock()`.
2. Keep the guard from `acquire_write_lock()` while you write. The lock is released when the guard is dropped.
3. Call `mark_file_changed(path)` after each write of a workspace file.
4. Publish the change event in Python after the Rust function returns.

The write lock excludes the native writes of each session on the same root, in this process and in other processes. `mark_file_changed` returns the new file generation and the new workspace revision. Native operations then see the new revision.

The short example does not check that the target stays in the workspace. Before you write, resolve the path with `resolve_contained_file` or `resolve_new_file` from `ovid-native-core`.

`validate_observed_lines(path, tag, lines)` checks that a reader saw each line of the current file content under the observation tag. Call it under the write lock before an edit that depends on what the reader saw.

### Publish change events

```python
from ovid_native.execution import run_native
from ovid_native.workspace.errors import WorkspaceConfigurationError
from ovid_native.workspace.models import WorkspaceSession
from ovid_native.workspace.service import NativeWorkspaceSession

from acme_text_writer import _native


class TextWriter:
    id = 'acme.text_writer'

    def __init__(self, session: WorkspaceSession) -> None:
        if not isinstance(session, NativeWorkspaceSession):
            raise WorkspaceConfigurationError('acme.text_writer requires a native workspace session')
        self._workspace = session.get_extension_workspace_v1()

    async def write_text(self, path: str, text: str) -> None:
        written, generation, revision = await run_native(
            lambda: _native.write_text(self._workspace.workspace, path, text)
        )
        self._workspace.changes.publish(path=written, operation='update', generation=generation, revision=revision)

    async def close(self) -> None:
        pass
```

`publish` accepts the operations `create`, `update`, `delete`, `move`, and `invalidate`. Give the target of a move in `destination`. Each path must be a normalized relative path with `/` separators. Use `.` for the root in an `invalidate` event. Another path raises `WorkspacePathError`.

FFF in `watch` mode applies the published paths before its next query. The capsule has no entry for change events, so Rust code never calls Python.

### ABI rules

- The capsule holds the `#[repr(C)]` table `OvidWorkspaceApiV1` from `ovid_native_ext::abi`.
- Each entry is an `extern "C"` function. It catches panics and returns an `OvidStatus`.
- Each text argument is a UTF-8 byte buffer with its length. Line numbers are one-based `u64` values.
- A compatible release only adds fields at the end of the table and increases `struct_size`. An extension that you built with an older `ovid-native-ext` continues to work.
- A breaking change uses a new capsule name, a new `abi_version`, and a new versioned accessor.
- Each capsule owns one reference to the workspace handle. A `BorrowedWorkspace` and a write lock guard each hold their own reference and release it when they are dropped.

All calls go through the function table. Thus your extension and `ovid-native` can use different Rust compiler versions and different crate versions.

### Example

The `examples/rust-extension` directory of the ovid-native repository contains a complete workspace extension. It has a maturin extension module on `ovid-native-ext` and a Python `TextWriter` that you register with `WorkspaceSessionBuilder.with_extension()`. Its tests show the write lock, the revision, the FFF change events, and the refusals. CI builds the example with another Rust compiler version than the `ovid-native` wheel.

## Run blocking work

Do not run blocking work on the event loop. Call `run_native` to run it in a worker thread. Call `run_native_translated` to also change native errors into your own error types with a `NativeErrorTranslator`.

## Versioning

Before version 1.0, a minor release can change the public API of `ovid_native`. In code that is not a plugin, pin the minor version in your dependencies.

A plugin is a distribution with an entry point in the `ovid_core.plugins.v1` group. It uses the names of the [plugin API v1](../api/plugins.md#plugin-api-v1), and it requires a minimum version of `ovid-core` and no maximum version. The Python modules of `ovid_native` are not part of that API.

`WORKSPACE_SERVICE_KEY.api_version` increments only for a change that breaks released plugins. A capability requires the version that it was built with. A session binding satisfies the capability when it has this version or names it in [`compatible_versions`](../api/extensions.md#service-versions). Otherwise, agent construction fails with an "is not bound" error that names the available versions. If you write your own session, declare the current version and implement all protocol members.
