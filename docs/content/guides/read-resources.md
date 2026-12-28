# Read resources

The `read` tool reads local paths and resource URLs through one router.
Applications, capabilities, and plugins add URL schemes and content formats with handlers.
The model learns one tool name for all of them.

`ReadCapability` is an explicit capability.
Installing Ovid Core does not add it to an agent.
The tool only reads. It does not write or edit a resource.

## Mount the read tool

Add `ReadCapability` to the capabilities of the agent:

```python
from ovid_core.agents import AgentDefinition
from ovid_core.read import ReadCapability, ResourceLimits


definition = AgentDefinition[AppDependencies, str](
    model=model,
    deps_type=AppDependencies,
    output_type=str,
    capabilities=(ReadCapability[AppDependencies](limits=ResourceLimits(output_chars=40_000)),),
    resource_schemes=(TicketSchemeHandler(),),
)
```

`AgentFactory.prepare` builds one `ResourceRouter` for each prepared agent.
The router contains the handlers of the factory, of the definition, and of the capabilities.
`AgentFactory.extend_prepared` builds the router again with the new capabilities.

An application with optional schemes can let the factory decide:

```python
prepared = await factory.prepare(definition)
agent = factory.build_prepared(factory.mount_read_tool(prepared, limits=ResourceLimits(output_chars=40_000)))
```

`mount_read_tool` adds `ReadCapability` only when the factory, the definition, or a capability has a scheme handler.
A content format alone does not add the tool, because a format needs a scheme that delivers the file.
Call the method after you added the last capability.
`fallback_schemes` are handlers that never add the tool alone.
Use one, for example, to tell the model why it cannot read local files.

`ReadCapability` contributes these values:

- The `read` tool, with `ToolEffect(kind='read', replay='safe')` and no static approval.
- One dynamic instruction that lists the active schemes and the registered content formats.

The instruction lists a scheme only when its `get_prompt_doc()` returns text.
The tool description names no scheme. It tells the model that the instruction lists the schemes and formats of the agent.
The instruction is absent when there is no scheme or format to list.

## Read a path or a URL

The `read` tool has these arguments:

| Argument | Meaning |
| --- | --- |
| `path` | A local path or a resource URL. |
| `offset` | The first line, page, or row, counted from 1. |
| `limit` | The number of lines, pages, or rows. |
| `sheet` | The sheet of a spreadsheet. The format handler reads it. |
| `operation` | An operation of the format handler, for example `outline`. |

The router reads the scheme from a `scheme://` prefix.
A scheme is a lowercase RFC 3986 scheme with two or more characters, for example `pr` or `acme.vault`.
The router compares schemes without case.
A path without a scheme goes to the `file` scheme handler.
Thus `C:\notes.txt` is a path, not a URL with the scheme `c`.

The `file` scheme handler receives the path without `file://`.
The other scheme handlers receive the full URL.

A scheme with `selectors='lines'` accepts a line selector at the end of the path:

| Selector | Lines |
| --- | --- |
| `:N` | Line `N`. |
| `:N-M` | Lines `N` to `M`. |
| `:N+K` | `K` lines from line `N`. |

The router removes the selector and converts it to `offset` and `limit`.
An explicit `offset` or `limit` argument replaces the value from the selector.
A scheme with `selectors='none'` or `selectors='opaque'` receives the URL as written.

The result text contains the URL, the content type, the window, and the content.
After a cut, it also names the call that reads the next window, for example `read(path='ticket://42', offset=201)`.
A resource with `framed=False` is a complete presentation, as [Complete presentations](#complete-presentations) describes.
The result metadata contains the URL, the scheme, the content type, `immutable`, `offset`, `next_offset`, `total`, `truncated`, and `dropped_files`.
It contains the metadata of the handler in its `resource` field.
The files of the resource go to `ToolResult.files`, and the model receives them after the text.

## Scheme handlers

A scheme handler implements the `SchemeHandler` protocol:

```python
from ovid_core.read import Resource, ResourceLimits, ResourceRequest, ResourceSpec
from ovid_core.tools import ToolExecutionContext


class TicketSchemeHandler:
    id = 'tickets'
    scheme = 'ticket'
    spec = ResourceSpec(backing='virtual', selectors='lines', immutable=True)

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        ticket = await load_ticket(url.split('://', 1)[1])
        return Resource(text=ticket.body, content_type='text/markdown')

    def get_prompt_doc(self) -> str | None:
        return '`ticket://<id>` reads the text of one ticket.'
```

`id` is a stable handler ID, and it must be unique in one agent.
`scheme` is the lowercase scheme without `://`.
`resolve` receives the `ResourceLimits` of the `read` tool.
`ResourceSpec` declares these facts:

| Field | Values |
| --- | --- |
| `backing` | `file` for local files, `virtual` for content that the handler makes, `remote` for content on another host. |
| `selectors` | `lines`, `none`, or `opaque`. The default is `none`. |
| `immutable` | The default `immutable` value of the resources. The default is `False`. |
| `read_tier` | `automatic` or `ask`. The default is `ask` for `remote` and `automatic` for the other backings. |

A `file`-backed scheme handler also implements `FileSchemeHandler.open_source(url, limits, context)`.
It returns a `ResourceSource` for the file, so a format handler can render the file.
`open_source` must not read the file eagerly.
It returns a source with a `ResourceStream` that reads lazily.
Agent construction fails with `AgentConstructionError` when a `file`-backed handler has no `open_source` method.

`resolve` returns a `Resource`:

| Field | Meaning |
| --- | --- |
| `text` | The text content. |
| `data` | Bytes for a format handler. Set a binary `content_type` with them. |
| `files` | `ToolFile` values for the model. |
| `content_type` | The media type. The default is `text/plain`. |
| `metadata` | JSON metadata of the handler. |
| `immutable` | `None` uses the `immutable` value of the scheme. |
| `offset`, `next_offset`, `total` | The paging facts, in lines, pages, or rows. |
| `tag` | The version tag of a text file, for the tools that edit it. The `read` tool gives it only to a [`run_code` script](code-mode.md#structured-script-results). The default is `None`. |
| `truncated` | `True` when a limit cut the window. |
| `dropped_files` | The number of files that the router dropped. The router sets this field. |
| `framed` | `False` when `text` is a complete presentation. The default is `True`. |

Leave `offset` as `None` to let the router select the line window of `text`.
Then `offset`, `next_offset`, and `total` count lines, and the router cuts the text to `output_chars`.
Set `offset` when the handler selected the window itself.
Then the handler should keep the text within `limits.output_chars`, and the router does not select a line window again.
For a framed resource, the router cuts a text over `output_chars` at that limit as a safety net.
The cut sets `truncated` and `over_limit`, and keeps the `offset` and `next_offset` of the handler.
The result text then also says: `The handler returned more than the output limit of N characters; the text was cut.`

### Complete presentations

Set `framed=False` when the text of the handler is a complete presentation that names its own continuation.
The `read` tool then returns the text of the handler as the result text, without the URL, content type, and window header.
It also does not add the cut notice or the next-window call, because the text names its continuation.
It adds the line about dropped files, because only the router knows about them.
The result metadata does not change.
A resource with `framed=False` must set `offset`, so the router never cuts or windows its text.
Thus the handler of an unframed resource must keep its text within `output_chars`.
A `Resource` with `framed=False` and no `offset` fails validation.
The `file` handler of `ovid_native.files` uses complete presentations for text and directory reads.

## Format handlers

A format handler implements the `FormatHandler` protocol:

```python
from ovid_core.read import Resource, ResourceLimits, ResourceRequest, ResourceSource


class SpreadsheetFormatHandler:
    id = 'sheets'
    media_types = ('text/csv',)
    extensions = ('.csv',)
    operations = ()
    sniff_bytes = 0

    def matches(self, head: bytes) -> bool:
        return False

    async def render(
        self,
        source: ResourceSource,
        request: ResourceRequest,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource:
        rows = parse_rows(await source.read())
        start = request.offset or 1
        window = rows[start - 1 : start - 1 + limits.rows]
        end = start - 1 + len(window)
        return Resource(
            text=render_rows(window, columns=limits.columns),
            offset=start,
            total=len(rows),
            next_offset=end + 1 if end < len(rows) else None,
            truncated=end < len(rows),
        )
```

`media_types` contains lowercase media types.
`extensions` contains lowercase extensions with the leading dot.
`operations` names the values that the `operation` argument accepts.
The router refuses an operation that the handler does not declare.

The format handler detects its own content, and Ovid Core keeps no signature table.
`sniff_bytes` is the number of head bytes that `matches(head)` needs.
A handler with `sniff_bytes = 0` does not detect content, and the router never calls its `matches`.
`matches` returns `True` when the head has the format of the handler.
It can use a maintained detector, for example `puremagic` in Python or the `infer` crate in Rust.
A ZIP-based format, such as DOCX or XLSX, must look inside the container, not only at the `PK\x03\x04` signature.

`ResourceSource` gives the bytes of one local file or of one scheme resource.
It has a `name`, a `size`, and an optional `media_type`.
It holds bytes or a `ResourceStream`.
`await source.read_head(size)` returns at most `size` bytes from the start, and does not read the rest of a stream.
`await source.read()` returns all bytes, also after a call to `read_head`.
A `ResourceStream` implements `read_head(size)` and `read()`, and creating it must not read the source.

The router selects a format handler in this sequence:

1. For a `file`-backed scheme, it uses the extension of the path.
2. If no format handler has that extension, it calls `open_source` and reads the head once. The head size is the largest `sniff_bytes` of the active sniffing handlers, and at most 8192 bytes.
3. It calls `matches(head)` on each active handler with `sniff_bytes > 0`, in handler ID order. Only the selected format handler reads all bytes.
4. If no handler matches, it calls `resolve`. Thus text files stay on the path of the file handler.
5. For a scheme resource with `data`, it uses the `content_type` of the resource, then the extension of the URL, and then the same detection on the head of the data.

When two or more handlers match, the router uses `resource_prefer`.
The key is the IDs of the matching handlers, sorted and joined with `|`, for example `acme.docx|other.docx`.
The value is the ID of the handler that renders the content.
Without a matching entry, the read gives `unsupported` diagnostic text that names the matching handlers and the key.
A scheme resource with `data` and no matching format handler gives `unsupported` diagnostic text.
A format result is always immutable.

### Images

`ovid_core.read.images.ImageFormatHandler` renders PNG, JPEG, GIF, and WebP images.
Its ID is `ovid_core.image`.
A read returns the text `<url> (<width>x<height>)`, one `BinaryContent` file with the image bytes, and `width` and `height` in the resource metadata.
The handler uses Pillow to read the type and size from the image header. It does not decode the pixels.
Install the `images` extra to use it, for example `ovid-core[images]`.
`matches` needs the first 16 bytes of the content, so `sniff_bytes` is 16.
An image whose header it cannot read gives `damaged` diagnostic text.
The router drops a file over `ResourceLimits.file_bytes`, so the model receives only the text for a large image.
Mount the handler only when the model accepts images, for example when `AgentBuildContext.image_input` is `True`.

`inspect_image(data)` returns an `ImageInfo` with the `media_type`, `width`, and `height` of the image bytes, or `None` when the header is not a readable PNG, JPEG, GIF, or WebP header.

## Register handlers

Register handlers in one of these places:

- A capability adds them to `CapabilityContributions.resource_schemes` and `CapabilityContributions.content_formats`.
- An application gives them to `AgentDefinition.resource_schemes` and `AgentDefinition.content_formats`.
- An application gives them to the `resource_schemes` and `content_formats` arguments of `AgentFactory`. The factory uses them for every agent that it prepares.
- A plugin registers them with `ScopedPluginRegistrar.register_resource_scheme()` and `ScopedPluginRegistrar.register_content_format()`. For the plugin rules, see [Plugins](../api/plugins.md#register-contributions).

`AgentCapabilityDescriptor.resource_schemes` contains the scheme names of a capability.
`AgentCapabilityDescriptor.content_formats` contains its format handler IDs.

`AgentFactory.extend_prepared` builds the router again, so the handlers of the added capabilities also serve reads.

A handler that a capability contributes follows the state of that capability.
When the capability is not active, for example a deferred capability that the model has not loaded, the scheme gives `unsupported` diagnostic text.
The instruction does not list the scheme or the formats of that capability.
The router reads this state from `RunContext.inactive_capabilities`.

Ovid Core reserves the `file`, `skill`, `http`, and `https` schemes.
Plugins cannot register them.
Capabilities and applications can register them.
A file handler, for example from `ovid_native.files`, registers the `file` scheme.

## Handler conflicts

Two scheme handlers for one scheme make agent construction fail with `AgentConstructionError`.
Two format handlers for one media type or one extension also make agent construction fail.
To select one handler, map the key to the handler ID in `AgentDefinition.resource_prefer`:

```python
definition = AgentDefinition[AppDependencies, str](
    model=model,
    deps_type=AppDependencies,
    output_type=str,
    capabilities=(ReadCapability[AppDependencies](),),
    resource_prefer={'pr': 'github.pr', 'application/pdf': 'acme.pdf', '.pdf': 'acme.pdf'},
)
```

A key is a scheme name, a media type, or an extension with the leading dot.
For content detection, a key is the sorted IDs of the matching format handlers, joined with `|`, as [Format handlers](#format-handlers) describes.
Agent construction also fails for an invalid scheme, an invalid media type, an invalid extension, or a handler ID that is registered two times.

## Limits

`ReadCapability(limits=ResourceLimits(...))` sets the read limits:

| Field | Default | Rule |
| --- | --- | --- |
| `input_bytes` | 20 MiB | The router refuses a source over this size before it calls the format handler. |
| `pages` | 20 | The format handler returns no more pages. |
| `rows` | 200 | The format handler returns no more rows. |
| `columns` | 50 | The format handler returns no more columns. |
| `file_bytes` | 5 MiB | The router drops a returned `BinaryContent` file over this size. |
| `output_chars` | 50,000 | The router cuts the text that it windows at the last whole line in this limit. A handler that sets `offset` keeps its text in this limit. The router cuts a longer framed text as a safety net. |

A cut sets `truncated`.
When the router selects the line window, a cut also sets `next_offset`.
A call with that offset returns the next window.
When the handler selected the window, the router keeps the `offset`, `truncated`, and `next_offset` of the handler.
It cuts only a framed text over `output_chars`, and then it sets `truncated` and `over_limit`.
A format handler always selects its window, so it keeps pages, rows, columns, and text in the limits.
When the router selects the window, a single line longer than `output_chars` is cut inside the line.
The router bounds the size of the input and of the text that it windows, but not the code of the handler.
Handlers run in the process with full permissions, like other plugins.

## Approval

A scheme with `read_tier='ask'` asks for approval for each read.
When the call is not approved, the `read` tool raises `ToolApprovalRequired` with `metadata={'scheme': ..., 'url': ...}`.
The run then defers the call through the existing approval path.
The approved call runs again with `approved=True` and returns the resource.
A scheme with `read_tier='automatic'` does not ask, so local reads do not ask.
An agent with a [permission policy](control-permissions.md) asks before the start of the tool instead, in the modes `ask` and `always_ask`.

A handler with `backing='file'` can also have the method `describe_access(url)`, which returns the paths of the read as a `CallAccess`.
`AccessDescriber` is the protocol of this method. Without it, a permission policy handles each read of the scheme as unknown.

## Errors

A handler raises `ResourceReadError(kind, message)` for an expected failure.
The kinds are `not_found`, `unsupported`, `damaged`, `encrypted`, `too_large`, and `denied`.
The `read` tool gives the model diagnostic text in a successful result, for example ``Cannot read `vault://a` (encrypted): The vault is locked``.
The router uses the same text for an unknown scheme, a missing format handler, and the input limit.

A local path without a `file` scheme handler gives this diagnostic text: ``Local file reads need a file handler, for example `ovid_native.files` ``.
Other exceptions stay tool errors.

## Agent Skills

`SkillsCapability` contributes a `virtual` and immutable `skill` scheme handler.
`skill://<name>` returns the `SKILL.md` text of the named skill, followed by a list of the other files in the folder of the skill.
The list gives sorted relative POSIX paths that the model can pass to `skill://<name>/<path>`.
It contains only regular files inside the folder, so it leaves out a symbolic link to a file outside the folder.
It shows at most 50 files, and then a line says that the folder has more files.
The handler stops the walk after the 51st file. There is no list when `SKILL.md` is the only file.
`skill://<name>/<path>` returns a text file in the folder of the skill.
The handler uses the configured directories in precedence order and the `include` or `exclude` selection.
A path outside the folder of the skill gives `denied`. This includes an absolute path and a symbolic link to a file outside the folder.
Two `SkillsCapability` values on one agent claim the `skill` scheme two times, so agent construction needs `resource_prefer`.

## Artifacts

`ToolOutputLimitsCapability` contributes a `virtual` and immutable `artifact` scheme handler, `ArtifactSchemeHandler`.
`artifact://<id>` returns the full text of a long tool output that the `spill` action saved in the artifact store.
The scheme has `selectors='lines'`, so `offset`, `limit`, and a line selector such as `artifact://<id>:100-200` select a line window.
The scheme has no pattern filter. Use a search tool that accepts `artifact://` addresses to find a text.
The handler reads the file line by line, so it never loads a large artifact into memory as a whole.
It sets `offset`, `next_offset`, and `total` for the window.
An unknown address, a malformed address, and an artifact of another conversation give `not_found`.
For the store and the capability, see [Tool output limits](../api/extensions.md#tool-output-limits).

## Web pages

A `ProviderCapability` with a `WebFetchCapabilityConfig` and the `local` or `auto` strategy contributes `http` and `https` scheme handlers:

```python
from ovid_core.capabilities import ProviderCapability, WebFetchCapabilityConfig
from ovid_core.read import ReadCapability


web = ProviderCapability[AppDependencies](
    id='web_fetch',
    config=WebFetchCapabilityConfig(strategy='local', allowed_domains=('docs.python.org',)),
)
capabilities = (web, ReadCapability[AppDependencies]())
```

The handlers use the upstream local fetch of Pydantic AI, so they need the `ovid-core[web-fetch]` extra.
Without the extra, the construction of the `ProviderCapability` raises `AgentConstructionError`, and the message names the extra.
The `local` strategy adds no separate fetch tool, so the model reads a web page with `read`.
The `auto` strategy also gives the provider-run fetch to a model that supports it.
The `native` strategy contributes no scheme.

The scheme handlers have `ResourceSpec(backing='remote', selectors='none', immutable=True)`.
They receive the full URL, so `https://host:8080/x` keeps its port and the router reads no line selector.
The fetch applies these rules:

- It refuses private, link-local, and cloud metadata addresses on each redirect.
- It applies `allowed_domains` and `blocked_domains`.
- It uses the upstream timeout of 30 seconds and the upstream download limit of 50 MiB.

A text response becomes Markdown text with the `text/markdown` content type, and the router pages it.
A JSON response becomes a JSON code block with the `application/json` content type.
The handler puts a `Title:` line before the text when the page has a title.
Other responses, for example a PDF or an image, go to the format handler of their media type.
Without a format handler, the read gives `unsupported` diagnostic text.

A web read asks for approval, because the default `read_tier` of a `remote` scheme is `ask`.
Set `WebFetchCapabilityConfig(read_tier='automatic')` to read web pages without approval.
The configuration refuses `read_tier='automatic'` with the `native` strategy.
A URL can carry data out of the agent, so the `ask` default limits this path.

A failed fetch gives diagnostic text with one of these kinds:

| Failure | Kind |
| --- | --- |
| A refused address or a blocked domain. | `denied` |
| The HTTP status 404 or 410. | `not_found` |
| A response over the download limit. | `too_large` |
| A timeout, another HTTP status, or another fetch or conversion failure. | `unsupported` |

The message shows the URL without user information, query, or fragment, and it contains no request or response header.

## Workspace files

`WorkspaceFilesCapability` from `ovid_native.files` contributes the `file` scheme handler `ovid_native.files`.
It has no `read` tool of its own, so mount it together with `ReadCapability`.
The handler keeps the native line selectors, `;` targets, directory trees, and observation receipts.
A format result of a workspace file records no receipt and cannot authorize an edit.
For the selectors and the byte reads, see [Safe workspace files](../native/files.md#read-through-the-read-tool).
