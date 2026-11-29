# Write your own capability

You can add your own workspace tools to an agent. Your capability uses the same workspace session as the native capabilities. It shares the root, the native handle, the observations and the lifecycle.

## Public modules

Import only from these modules. A module or a name with a leading underscore is private. A private module can change in any release.

| Module | Contents |
| --- | --- |
| `ovid_native.workspace.capability` | `WorkspaceCapability`, the base class for a capability that uses a workspace session, and `WorkspaceToolCapability`, the base class that adds `wire_names`, `descriptions`, and `instructions` |
| `ovid_native.workspace.toolsets` | `WorkspaceTool`, `WorkspaceResultTool`, `WorkspaceSourceTool`, `WorkspaceSourceToolset`, `WorkspaceStepToolset`, `BoundWorkspaceToolset`, `ToolText` and `file_page_notices` |
| `ovid_native.execution` | `run_native`, `run_native_translated`, `NativeErrorTranslator` and `NativeCancellation` |
| `ovid_native.workspace.models` | The `WorkspaceSession` protocol and the provider protocols |
| `ovid_native.workspace.operations` | `WorkspaceOperation`, `WORKSPACE_SERVICE_KEY` and `workspace_ref` |
| `ovid_native.workspace.extensions` | `WorkspaceExtension`, the protocol for a domain that shares the workspace session, and `WorkspaceExtensionFactory` |
| `ovid_native.workspace.evidence` | Source presentation and observation metadata |
| `ovid_native.workspace.service` | `NativeWorkspaceSession` and `workspace_binding` |
| `ovid_native.workspace.builder` | `WorkspaceSessionBuilder` |

## Write a capability

Subclass `WorkspaceCapability`. It is a [`ServiceCapability`](../api/plugins.md#service-capabilities) for the workspace service key. `bind` resolves the session that the `workspace` field names. Implement two methods:

- `_required_operations` returns the workspace operations that your tools use. Agent construction fails when the session does not have one of them.
- `_contribute` receives the bound session and returns the tools and the instructions.

Override `_required_features` to also require extension IDs. The default returns the values of `_required_operations`.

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

    async def _content(self, arguments: LineCountArgs) -> BaseModel:
        read = await self._provider.files.read_file(WorkspaceFileReadRequest(path=arguments.path))
        return LineCount(root=str(self._provider.root), lines=read.total_lines)


@dataclass(frozen=True, slots=True, kw_only=True)
class LineCountCapability(WorkspaceCapability[None]):
    id: str = field(default='line_count', init=False)
    description: str = field(default='Workspace line counts', init=False)

    def _required_operations(self) -> frozenset[WorkspaceOperation]:
        return frozenset((WorkspaceOperation.FILES,))

    def _contribute(self, session: WorkspaceSession) -> CapabilityContributions[None]:
        return CapabilityContributions(tools=(LineCountTool(provider=session),))
```

Add `LineCountCapability()` to `AgentDefinition.capabilities`, next to the binding from `workspace_binding(workspace)`.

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


workspace = WorkspaceSessionBuilder.native(root=Path('/workspace/project')).with_extension(GitService).build()
git = workspace.extension('acme.git', GitService)
```

The session creates the extensions after the native services, in registration order. Session construction fails when:

- an extension ID has no namespace (`WorkspaceConfigurationError`)
- two extensions have the same ID (`WorkspaceConfigurationError`)
- an edit mode provider requires a feature that the session does not have (`WorkspaceConfigurationError`)
- a factory raises an error

When construction fails, the session closes all extensions that it created, in reverse order. This includes the rejected extension. Then it closes the native services and the native handle, and raises the original error. A failure during this cleanup is added to the original error as a note. This cleanup runs `close()` in a separate event loop on a worker thread, because the constructor is synchronous.

`session.features` contains the operation values and the extension IDs. `workspace_binding` publishes these features. A capability that requires `acme.git` binds only when the session has that extension. Otherwise, agent construction fails with `AgentServiceCompatibilityError`.

`session.extension(id, type_)` returns the extension with that ID:

- An unknown ID raises `WorkspaceOperationUnavailableError`.
- An extension that is not an instance of `type_` raises `WorkspaceConfigurationError`.

An edit mode provider can name extension IDs in `required_operations`, next to `WorkspaceOperation` members.

`close()` closes the extensions in reverse registration order. Then it closes the native services and the native handle. When the `close()` of an extension fails, the session still closes the other extensions and the native handle. Then it raises the first error.

## Run blocking work

Do not run blocking work on the event loop. Call `run_native` to run it in a worker thread. Call `run_native_translated` to also change native errors into your own error types with a `NativeErrorTranslator`.

## Versioning

Before version 1.0, a minor release can change the public API. Pin the minor version in your dependencies.

A change to the `WorkspaceSession` protocol always increments `WORKSPACE_SERVICE_KEY.api_version`. A capability requires the version that it was built with. A session binding with a different version does not satisfy the capability, and agent construction fails with an "is not bound" error. If you write your own session, declare the current version and implement all protocol members.
