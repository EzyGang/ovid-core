# Ovid Native

`ovid-native` provides Rust-backed operations and Ovid tool integrations. Applications install the package and explicitly add the capabilities they need to an `AgentDefinition`. Installation never activates tools or changes an agent definition.

## Install a capability profile

Declare each capability profile the application uses:

```toml
[project]
dependencies = [
  "ovid-native[ast,fff,files,search]>=0.4.0,<0.5.0",
]
```

Use the aggregate profile when the application needs every shipped integration:

```toml
[project]
dependencies = [
  "ovid-native[all]>=0.4.0,<0.5.0",
]
```

Every `ovid-native` wheel contains the complete supported native surface.
Extras select the Python-only dependencies for a capability.
The `images` profile installs Pillow for the [image tool](images.md), and `[all]` includes it.
AST, FFF, files, and search currently have no extra Python dependencies.
Their named profiles and the base package resolve to the same files.
Declaring a profile records the application dependency contract.
The profile can also include future domain dependencies.

Python installers do not retain the requested extra as runtime state.
Code cannot reliably reject a base installation after dependency resolution.
Explicit capability composition and Ovid tool approval protect agent access.

## Import from the owning module

Keep `ovid_native.__init__` and `ovid_native.workspace.__init__` empty.
Import each public value from its owning module:

```python
from ovid_native.ast import AstCapability, AstEngine
from ovid_native.fff import FffCapability, FffEngine
from ovid_native.files import WorkspaceFilesCapability
from ovid_native.search import SearchCapability, SearchEngine, SearchLimits
from ovid_native.snapshots.git import GitSnapshotStore
from ovid_native.snapshots.hook import SnapshotHook
from ovid_native.workspace.builder import WorkspaceSessionBuilder
from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding
```

The direct engine classes remain available for application calls.
Agent capabilities resolve providers from one named workspace service.
They do not accept independently rooted engines.

## Add native tools to an agent

```python
from pathlib import Path

from ovid_core.agents import AgentDefinition
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from ovid_native.ast import AstCapability
from ovid_native.fff import FffCapability
from ovid_native.search import SearchCapability
from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding


workspace = NativeWorkspaceSession(root=Path('/workspace/project'))

definition = AgentDefinition[AppDependencies, str](
    model=ModelRef(name='primary'),
    deps_type=AppDependencies,
    output_type=str,
    services=AgentServices((create_workspace_binding(workspace),)),
    capabilities=(
        SearchCapability(),
        AstCapability(),
        FffCapability(wire_names={'grep': 'fff_grep'}),
    ),
)
```

Each capability contributes a bounded set of tools:

- `WorkspaceFilesCapability` contributes `write`, one selected edit tool, and the `file` scheme handler of the Ovid Core `read` tool. Add `ReadCapability` from `ovid_core.read` to get the `read` tool.
- `WorkspaceFileReadsCapability` contributes only the `file` scheme handler, for an agent that must not change files.
- `SearchCapability` contributes `glob` and `grep`.
- `FffCapability` contributes `find_files`, indexed `grep`, and `multi_grep`.
- `FffCapability` can also contribute native `glob`.
- `AstCapability` contributes `ast_grep`, `ast_edit_preview`, and `ast_edit_apply`.
- `ViewImageCapability` contributes `view_image`, for a model that cannot read images.
- `ShellCapability` contributes `shell`, which runs a command.
- `ShellJobsCapability` contributes `shell_start`, `shell_status`, `shell_output` and `shell_cancel`, for commands in the background.

`WorkspaceFilesCapability` and `SearchCapability` tools are in the tool list from the first model request.
`AstCapability` and `FffCapability` are deferred capabilities.
The model must call `load_capability` with the ID `ovid_native.ast` or `ovid_native.fff` before it can see or call their tools.

By default, a native tool failure does not stop the run.
Ovid Core returns the failure to the model as a tool result.
Refer to [Tool failure results](../api/extensions.md#tool-failure-results).

`AgentFactory` uses the existing capability adapter.
It needs no native-specific configuration.

All capabilities resolve the same root, native handle, session identity, revision domain, and lifecycle.
Search already uses the wire name `grep`, so FFF renames its `grep` tool to `fff_grep` here.
FFF contributes `find_files`, `fff_grep`, and `multi_grep` after the model loads `ovid_native.fff`.
Use distinct binding names only for deliberate multi-workspace agents.

Missing services or operations stop agent construction.
Open the session with `async with`, or call `await workspace.close()` when the agent lifetime ends.
Close is idempotent.
It stops the lazily started FFF provider before it closes the shared native handle.

## Add native capabilities from configuration

Each native capability has a serialization name.
The name is the same as the capability ID:

| Capability | Serialization name |
| --- | --- |
| `WorkspaceFilesCapability` | `ovid_native.files` |
| `WorkspaceFileReadsCapability` | `ovid_native.file_reads` |
| `SearchCapability` | `ovid_native.search` |
| `FffCapability` | `ovid_native.fff` |
| `AstCapability` | `ovid_native.ast` |

`ViewImageCapability` needs an agent, so configuration cannot add it.
Configuration also cannot add `ShellCapability` and `ShellJobsCapability`, because it must not turn off the approval of a command.

Give the types to `AgentFactory` in the `capability_types` argument.
Then `OvidConfig.capabilities` can add them.
The spec `args` are the constructor arguments, for example `workspace`, `defer_loading`, `wire_names`, `descriptions`, and `instructions`.
All of these arguments are JSON values.

```python
from ovid_core import AgentFactory
from ovid_core.config.models import OvidConfig
from ovid_native.ast import AstCapability
from ovid_native.fff import FffCapability
from ovid_native.files import WorkspaceFilesCapability
from ovid_native.search import SearchCapability

config = OvidConfig(
    models=models,
    capabilities=(
        {'type': 'ovid_native.search'},
        {'type': 'ovid_native.fff', 'args': {'wire_names': {'grep': 'fff_grep'}}},
    ),
)
factory = AgentFactory(
    config=config,
    capability_types=(WorkspaceFilesCapability, SearchCapability, FffCapability, AstCapability),
)
```

The agent definition must still bind the workspace service with `create_workspace_binding(workspace)`.
The agent diagnostics show each of these capabilities with the source `configuration`.
An argument that is not valid stops agent construction with `ConfigurationError`.
The error message names the capability type.
Refer to [Capabilities from configuration](../api/extensions.md#capabilities-from-configuration).

## Tool identity and tool text

Each native capability, toolset, and tool has a stable ID in the `ovid_native` namespace.
The model does not see the tool ID.
It sees the wire name of the tool.

| Capability | Capability ID | Tool IDs | Default wire names |
| --- | --- | --- | --- |
| `WorkspaceFilesCapability` | `ovid_native.files` | `ovid_native.files.write`, `ovid_native.files.edit.hashline`, `ovid_native.files.edit.replace`, `ovid_native.files.edit.patch`, `ovid_native.files.edit.apply_patch` | `write`, `edit` |
| `SearchCapability` | `ovid_native.search` | `ovid_native.search.glob`, `ovid_native.search.grep` | `glob`, `grep` |
| `FffCapability` | `ovid_native.fff` | `ovid_native.fff.glob`, `ovid_native.fff.find_files`, `ovid_native.fff.grep`, `ovid_native.fff.multi_grep` | `glob`, `find_files`, `grep`, `multi_grep` |
| `AstCapability` | `ovid_native.ast` | `ovid_native.ast.grep`, `ovid_native.ast.edit_preview`, `ovid_native.ast.edit_apply` | `ast_grep`, `ast_edit_preview`, `ast_edit_apply` |
| `ViewImageCapability` | `ovid_native.images` | `ovid_native.images.view` | `view_image` |
| `ShellCapability` | `ovid_native.shell` | `ovid_native.shell.run` | `shell` |
| `ShellJobsCapability` | `ovid_native.shell_jobs` | `ovid_native.shell_jobs.start`, `ovid_native.shell_jobs.status`, `ovid_native.shell_jobs.output`, `ovid_native.shell_jobs.cancel` | `shell_start`, `shell_status`, `shell_output`, `shell_cancel` |

The dynamic toolset IDs are `ovid_native.files.edit_mode`, `ovid_native.search.source`, `ovid_native.fff.source`, and `ovid_native.ast.source`.

Each of these capabilities has three fields for the model-facing text:

- `wire_names` changes the wire name of a tool.
- `descriptions` changes the description of a tool.
- `instructions` replaces the instructions of the capability.

A key of `wire_names` or `descriptions` is the tool ID without the capability ID prefix.
For example, the key for `ovid_native.files.edit.hashline` is `edit.hashline`.
The key for `ovid_native.fff.grep` is `grep`.

```python
FffCapability(
    include_glob=True,
    wire_names={'grep': 'fff_grep', 'glob': 'fff_glob'},
    descriptions={'grep': 'Search the indexed notes.'},
)
```

A new wire name keeps the input format and the grammar of the tool.
The four edit tools can share one wire name because the model sees only one edit tool in a step.

The capability raises `WorkspaceConfigurationError` at construction in these conditions:

- A key does not name an enabled tool of the capability.
- A wire name does not match `^[A-Za-z0-9_-]{1,64}$`.
- Two tools that the model can see in one step have the same wire name.
- A description or the instructions are empty.

The default FFF instructions use the current wire names.
The default instructions of the other capabilities name the default wire names.
When you rename their tools, also set `instructions`.

The default texts are public constants of each domain.
For example, `ovid_native.files.tools` has `READ_DESCRIPTION`, `WRITE_DESCRIPTION`, and `FILES_TOOL_INSTRUCTIONS`.
`ovid_native.files.edit_tools` has `HASHLINE_DESCRIPTION`, `REPLACE_DESCRIPTION`, `PATCH_DESCRIPTION`, and `APPLY_PATCH_DESCRIPTION`.
Use `HASHLINE_EXAMPLES` from `ovid_native.files.hashline` to put the Hashline syntax examples in your own `edit.hashline` description.

## Build and override a workspace

`WorkspaceSessionBuilder.create_native(root=..., ast_limits=AstLimits(...))` creates native defaults.
The AST limits control search and proposal retention.
`create_native` also accepts `state_dir`, for [recoverable edits](files.md#recover-interrupted-edits), and `enabled_operations`.
Without them, the session has no journal and enables the default native operations.
`with_native_ast(limits=...)` applies the same immutable limits to view-backed AST.
Provider selectors cover files, observations, search, AST, FFF, and stable local views.

You can select each slot once.
The builder validates required methods immediately.
A rootless workspace requires explicit providers.

Provider protocols use only Ovid request and result models.
`WorkspaceViewProvider.acquire_view()` supplies a contained, read-only local view.
The absolute view has one stable revision for its context lifetime.
Native search and AST use bounded view contexts.
FFF retains one view during indexing and closes it with the session.

View-backed AST proposals use the configured maximum count and monotonic TTL.
They revalidate the view revision and current files before commit.
The files provider performs the commit.

Plugins register namespaced service, capability, and custom edit-mode factories.
Installation alone changes no agent.
`ovid_native.workspace.plugins.activate_workspace_services()` applies selected configurators to an unfrozen `WorkspaceSessionBuilder`.
It then publishes the completed binding and owns reverse-order shutdown.
Applications can still construct `SearchEngine`, `AstEngine`, and `FffEngine` directly.

## Runtime compatibility

```python
from ovid_native.runtime import get_runtime_info

info = get_runtime_info()
print(info.api_version)
```

`api_version` protects the private Python and Rust boundary.
The engine and workspace classes reject an extension with a different API version.
The package version and declared `ovid-core` range protect public compatibility.
Domain metadata remains available from `ovid_native.ast.get_ast_grep_version` and `ovid_native.fff.get_fff_version`.

The following guides contain direct API and agent-tool examples:

- [safe workspace files](files.md)
- [workspace search](search.md)
- [warm indexed FFF search](fff.md)
- [AST search and rewrites](ast.md)
- [file and program discovery](discovery.md)
- [project rules and Git facts](project.md)
- [questions about images](images.md)
- [shell tools and background commands](shell.md)
- [workspace snapshots and undo](snapshots.md)
