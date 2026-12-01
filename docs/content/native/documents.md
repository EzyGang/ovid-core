# Documents and tables

`ovid_native.documents` reads files that the text tools of `ovid_native.files` reject. Examples are PDF and DOCX documents, spreadsheets, CSV files, UTF-16 and Latin-1 text, and images. All operations are read-only. Their results carry no observation receipt, so they never authorize an edit.

## Register the extension

The documents domain is a workspace extension with the ID `ovid_native.documents`. It shares the root and the native handle of a `NativeWorkspaceSession`. Register the factory on the session builder:

```python
from pathlib import Path

from ovid_native.documents.extension import documents_extension
from ovid_native.workspace.builder import WorkspaceSessionBuilder


workspace = WorkspaceSessionBuilder.native(root=Path('/workspace/project')).with_extension(documents_extension).build()
```

The factory accepts only a rooted `NativeWorkspaceSession` without provider overrides. Session construction fails in these cases:

- A session that is not a `NativeWorkspaceSession` causes `WorkspaceConfigurationError`.
- A rootless session causes `WorkspaceConfigurationError`.
- A session with a provider override causes `WorkspaceConfigurationError`.
- A session without the `change_events` operation causes `WorkspaceOperationUnavailableError`.

To change the limits, give a partial function to the builder:

```python
from functools import partial

from ovid_native.documents.models import DocumentLimits


builder.with_extension(partial(documents_extension, limits=DocumentLimits(max_rows=100)))
```

## Add the tools to an agent

`DocumentsCapability` requires the `ovid_native.documents` feature. Agent construction fails with `AgentServiceCompatibilityError` when the bound session does not have the extension.

```python
from ovid_core.agents import AgentDefinition
from ovid_core.routing.models import ModelRef
from ovid_core.services import AgentServices
from ovid_native.documents.capability import DocumentsCapability
from ovid_native.workspace.service import workspace_binding


definition = AgentDefinition[None, str](
    model=ModelRef(name='primary'),
    deps_type=type(None),
    output_type=str,
    services=AgentServices((workspace_binding(workspace),)),
    capabilities=(DocumentsCapability(),),
)
```

The capability adds three read tools:

| Tool ID | Wire name | Result |
| --- | --- | --- |
| `ovid_native.documents.inspect` | `inspect_file` | Size, SHA-256 digest, detected type, and text encoding. An image within `max_file_bytes` is attached. |
| `ovid_native.documents.extract` | `extract_document` | PDF pages or DOCX sections as Markdown. `include_original=True` also attaches the source file. |
| `ovid_native.documents.read_table` | `read_table` | The header row and a window of data rows from XLSX, XLS, ODS, or CSV files. |

The tools send files to the model through `ToolResult.files` as `BinaryContent`. The tool applies the `max_file_bytes` limit, because Ovid Core applies no file limit. When a file is larger than the limit, the text result tells the model that the file is not attached. When a model cannot read a file type, Pydantic AI replaces the file with a note.

The capability takes `wire_names`, `descriptions`, and `instructions`, like the other workspace capabilities. The keys are `inspect`, `extract`, and `read_table`.

## Expected read errors

An expected read error is diagnostic text in a successful tool result, like the files `read` tool. The metadata has `status='error'` and the error type. Each message names the path and the limit that failed. These errors are expected:

- an unsupported format (`DocumentsFormatError`)
- a damaged document, an encrypted PDF, or a ZIP entry with a compression method other than stored or deflated (`DocumentsFormatError`)
- an input that is larger than `max_input_bytes` (`DocumentsLimitError`)
- a container that expands beyond `max_decompressed_bytes` (`DocumentsLimitError`)

The tools raise the other errors, for example `DocumentsPathError` for a path outside the workspace root.

## Use the engine directly

`session.extension('ovid_native.documents', DocumentsExtension).engine` returns the `DocumentsEngine`. Each method is async and takes a request model from `ovid_native.documents.models`:

| Method | Request | Operation |
| --- | --- | --- |
| `inspect` | `DocumentInspectRequest` | Size, digest, format, MIME type, and encoding guess. `max_data_bytes` keeps the bytes of a small file. |
| `read_bytes` | `DocumentBytesRequest` | One byte range. The length is at most `max_read_bytes`. |
| `decode_text` | `DocumentDecodeRequest` | Text in the encoding that a label names, or in the detected encoding. |
| `extract` | `DocumentExtractRequest` | PDF pages or DOCX sections from `offset`, at most `limit` and `max_pages`. |
| `read_table` | `DocumentTableRequest` | The header row and data rows from `offset`, at most `limit` and `max_rows`. |

`decode_text` selects the encoding in this order:

1. the encoding label of the request, for example `latin1`
2. a byte order mark, for example UTF-16LE
3. UTF-8, when all bytes are valid UTF-8
4. the guess of the `chardetng` detector

The result tells which step selected the encoding: `label`, `bom`, `utf-8`, or `detected`.

## Limits

`DocumentLimits` sets these bounds:

| Field | Default | Effect |
| --- | --- | --- |
| `max_input_bytes` | 64 MiB | A larger file causes `DocumentsLimitError`. |
| `max_pages` | 50 | Maximum PDF pages or DOCX sections in one result. |
| `max_rows` | 500 | Maximum data rows in one table result. |
| `max_columns` | 100 | Maximum columns in one table result. |
| `max_decompressed_bytes` | 64 MiB | A larger DOCX, XLSX, or ODS content causes `DocumentsLimitError`. |
| `max_text_chars` | 1,000,000 | `decode_text` truncates the text and sets `truncated`. |
| `max_read_bytes` | 1 MiB | Maximum length of one byte range. |
| `max_file_bytes` | 5,000,000 | Maximum size of a file that a tool attaches. |

The page, row, and column limits truncate a result. The tool result gives the next `offset`.

Each operation reads the file in chunks and checks for cancellation between chunks. When an agent run or a tool timeout cancels the call, the native work stops at the next check. The PDF parser has no internal checks, so one PDF parse step finishes before the cancellation takes effect.

## Formats

- PDF uses the pure-Rust `pdf-inspector` crate. It does not run OCR. A scanned page gives no text.
- DOCX headings start new sections. Paragraphs and tables keep their document order. Tables become Markdown tables.
- XLSX, XLS, and ODS use `calamine`. Cell values are text.
- CSV uses the detected encoding. A `.tsv` file uses the tab delimiter.
- Format detection uses the file content. Only CSV detection uses the file extension.
