# Documents and tables

`ovid_native.documents` gives a reader contract and three read-only tools for document files. Ovid Native contains no document parsers. A reader package adds the parsers as workspace extensions. The capability applies one shared policy to all readers.

This guide has two parts:

- [Add the tools to an agent](#add-the-tools-to-an-agent) is for application integrators.
- [Write a document reader](#write-a-document-reader) is for reader authors.

## Add the tools to an agent

`DocumentsCapability` contributes these tools:

| Tool ID | Wire name | Reader | Result |
| --- | --- | --- | --- |
| `ovid_native.documents.inspect_file` | `inspect_file` | Not necessary | Size, SHA-256 digest, MIME type, and the IDs of the readers that can open the file |
| `ovid_native.documents.extract_document` | `extract_document` | `extract` | Pages or sections as Markdown |
| `ovid_native.documents.read_table` | `read_table` | `table` | The header and a window of rows and columns as a Markdown table |

The capability requires a workspace session with a root. Register the readers on the session before you build it:

```python
from pathlib import Path

from ovid_core.agents import AgentDefinition
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from ovid_native.documents import DocumentsCapability
from ovid_native.workspace.builder import WorkspaceSessionBuilder
from ovid_native.workspace.service import workspace_binding

from acme_readers import PdfReader


workspace = WorkspaceSessionBuilder.native(root=Path('/workspace/project')).with_extension(PdfReader).build()

definition = AgentDefinition[None, str](
    model=ModelRef(name='primary'),
    deps_type=type(None),
    output_type=str,
    services=AgentServices((workspace_binding(workspace),)),
    capabilities=(DocumentsCapability(),),
)
```

`acme_readers.PdfReader` is an example reader. Without a reader, only `inspect_file` gives a useful result. The other tools tell the model that no reader is available for the format.

`inspect_file` calculates the SHA-256 digest only when the file is not larger than `max_input_bytes`. For a larger file, the result gives the size and the MIME type, and it tells the model that the digest was not calculated. A worker thread reads the file in chunks, and it stops at the next chunk when the tool call is cancelled.

### Capability arguments

`DocumentsCapability` takes these arguments, next to `workspace`, `defer_loading`, `wire_names`, `descriptions`, and `instructions`:

- `prefer` maps a format to the ID of the reader that serves it, for example `{'.pdf': 'acme.pdf'}`.
- `limits` is a `DocumentLimits` value with the caps of the tools.

| `DocumentLimits` field | Default | Effect |
| --- | --- | --- |
| `max_input_bytes` | 64 MiB | A larger file gives diagnostic text, and the reader does not run. `inspect_file` does not calculate the digest of a larger file. |
| `max_pages` | 50 | The maximum number of pages or sections in one result. |
| `max_rows` | 500 | The maximum number of data rows in one result. |
| `max_columns` | 100 | The maximum number of columns in one result. |
| `max_file_bytes` | 5,000,000 | A larger original file is not returned in `ToolResult.files`. |

The serialization name is `ovid_native.documents`. In configuration, `limits` is a JSON object with the field names above:

```python
config = OvidConfig(
    models=models,
    capabilities=(
        {
            'type': 'ovid_native.documents',
            'args': {'prefer': {'.pdf': 'acme.pdf'}, 'limits': {'max_rows': 200}},
        },
    ),
)
```

### Reader selection

The capability finds the readers when it binds to the session. It examines each extension ID in `session.features` and keeps the extensions that satisfy `DocumentReader`. This search does not change the session protocol.

Binding raises `WorkspaceConfigurationError` in these conditions:

- The session has no root.
- Two readers declare one format, and `prefer` does not name one of them for that format.
- A `prefer` entry names a reader that does not declare the format.

The format keys are case-insensitive. For each call, the tool uses the reader of the MIME type of the file, and then the reader of the file extension. The tool selects the first reader that supports the operation.

The MIME type comes from the file extension and the built-in table of the Python `mimetypes` module. The host MIME tables and the Windows registry have no effect, so the guess is the same on every operating system. When the extension gives no type, a small table of magic bytes identifies PDF, PNG, JPEG, GIF, ZIP, and OLE files.

### Shared policy

The capability applies these rules before and after each reader call:

- A path must be relative to the workspace root. After symlink resolution, a path outside the root raises `WorkspacePathError`.
- A path that does not identify a file raises `WorkspacePathError`.
- The input byte cap applies before a reader runs.
- The page, row, and column caps truncate the reader result. A truncated result gives the next offset, for example `[Rows 1-500 of 2000. Continue with offset=500.]`.
- `extract_document` with `include_original=True` returns the original file in `ToolResult.files` when the file is not larger than `max_file_bytes`.
- The results contain no observation receipts. Thus, they never authorize edits.

The `metadata` of a result holds `next_offset` and, for `read_table`, `next_column_offset`. The value is `null` when no more data is available.

### Errors

These conditions give diagnostic text in a successful result, like the `read` tool of the files capability:

- A reader raises `DocumentReadError`.
- No reader supports the format and the operation.
- The file is larger than `max_input_bytes`.

The text names the path and the kind, for example `Cannot read report.pdf (encrypted): the document is encrypted.` The `metadata` holds `status: error`, `path`, and `kind`. Other errors stay tool errors.

### Cancellation

Readers own their cancellation. The capability adds no timeout of its own.

## Write a document reader

A reader is a [workspace extension](extend.md#add-a-workspace-extension) that also satisfies the `DocumentReader` protocol:

- `id` is a globally namespaced ID, for example `acme.pdf`.
- `formats` is a `frozenset` of MIME types and file extensions, for example `application/pdf` and `.pdf`. The capability compares them without case.
- `operations` is a `frozenset` with `extract`, `table`, or both.
- `async extract(path, request, limits)` returns `DocumentText`.
- `async read_table(path, request, limits)` returns `TableWindow`.
- `async close()` releases the resources of the reader.

`path` is an absolute `Path` inside the workspace root. `limits` is the `DocumentLimits` value of the capability. A reader must not return more than the request asks for.

```python
from pathlib import Path

from ovid_native.documents import (
    DocumentLimits,
    DocumentReadError,
    DocumentSection,
    DocumentText,
    ExtractRequest,
    TableRequest,
    TableWindow,
)
from ovid_native.workspace.models import WorkspaceSession


class PdfReader:
    id = 'acme.pdf'
    formats = frozenset({'application/pdf', '.pdf'})
    operations = frozenset({'extract'})

    def __init__(self, session: WorkspaceSession) -> None:
        del session

    async def extract(self, path: Path, request: ExtractRequest, limits: DocumentLimits) -> DocumentText:
        pages = await parse_pdf(path, max_bytes=limits.max_input_bytes)
        window = pages[request.offset : request.offset + request.limit]
        return DocumentText(
            offset=request.offset,
            total=len(pages),
            sections=tuple(DocumentSection(markdown=page) for page in window),
        )

    async def read_table(self, path: Path, request: TableRequest, limits: DocumentLimits) -> TableWindow:
        raise DocumentReadError('unsupported')

    async def close(self) -> None:
        pass
```

`parse_pdf` stands for the parser of the reader package. Run blocking parser work off the event loop.

### Requests and results

| Model | Fields |
| --- | --- |
| `ExtractRequest` | `offset` (zero-based first page or section) and `limit` (maximum count) |
| `DocumentText` | `unit` (`page` or `section`), `offset`, `total`, `sections`, and `truncated` |
| `DocumentSection` | optional `title` and `markdown` |
| `TableRequest` | `sheet`, `offset`, `limit`, `column_offset`, and `column_limit` |
| `TableWindow` | `sheets`, `sheet`, `header`, `rows`, `offset`, `column_offset`, `total_rows`, `total_columns`, and `truncated` |

The header is not a data row. `offset` and `total_rows` count data rows only. Set `truncated` when the reader shortened the text of a returned page, section, or cell. The capability calculates the next offsets.

### Expected failures

Raise `DocumentReadError(kind, detail)` for an expected failure. The kinds are:

- `unsupported`: the reader cannot read this file or this variant of the format.
- `damaged`: the file is not valid.
- `encrypted`: the file needs a password.
- `too_large`: the file or its decompressed content exceeds a limit of the reader.

`detail` is optional text for the model. Do not put sensitive file content in it. Any other exception is a tool error.

### Cancellation

The reader owns the cancellation of its work. When the agent run cancels a tool call, the reader coroutine gets `asyncio.CancelledError`. A reader that runs work in a thread or in Rust must stop that work. A Rust reader can use `WorkControl` from `ovid-native-core`.

### Register a reader from a plugin

A plugin can add a reader to the workspace that a plugin provider builds. Register a service configurator for the workspace provider. The configurator gets the unbuilt builder through `require_workspace_builder` and adds the reader:

```python
from typing import Any

from ovid_core.plugins import PluginActivationContext
from ovid_core.services import AgentServiceBinding
from ovid_native.workspace.plugins import require_workspace_builder
from pydantic import JsonValue

from acme_readers import PdfReader


def add_readers(
    binding: AgentServiceBinding[Any],
    *,
    context: PluginActivationContext,
    config: dict[str, JsonValue],
) -> AgentServiceBinding[Any]:
    del context, config
    require_workspace_builder(binding).with_extension(PdfReader)
    return binding


registrar.register_service_configurator_factory(
    id='acme.readers',
    provider_id='example.workspace',
    factory=add_readers,
)
```

`activate_workspace_services` runs the configurator before it builds the session. Refer to [Custom providers and plugins](files.md#custom-providers-and-plugins).

### Trust

A reader runs in the application process with full permissions, like other plugins. The capability bounds the paths and the input size. It does not bound the parser.
