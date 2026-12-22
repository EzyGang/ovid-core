# Run tools from code

Code mode gives the model one more tool, `run_code`. The model writes a short Python script, and the script calls the agent tools as functions. Every tool also stays a direct tool. Use code mode when the model must make many read calls and combine their results.

Code mode is an explicit provider capability. Installing Ovid Core does not add it to an agent.

## Turn on code mode

Add a `ProviderCapability` with a `CodeModeCapabilityConfig`:

```python
from ovid_core.capabilities import CodeModeCapabilityConfig, ProviderCapability


code_mode = ProviderCapability(id='code_mode', config=CodeModeCapabilityConfig())
```

Add `code_mode` to `AgentDefinition.capabilities`.

| Field | Default | Meaning |
| --- | --- | --- |
| `max_tool_calls` | `100` | The maximum number of tool calls in one script. |
| `max_duration_seconds` | `30` | The maximum run time of one script. The time that the script waits for a tool does not count. |
| `max_memory_bytes` | `268435456` | The maximum memory of the sandbox, 256 MiB. |

All values must be positive.

## Tools that a script can call

A script can call a tool when all these conditions are true:

- The tool kind is `function`. A tool that requires approval has the kind `unapproved`, so a script cannot call it.
- The tool effect is `ToolEffect(kind='read', replay='safe')`. An MCP tool gets this effect from its `readOnlyHint` and `idempotentHint` annotations.
- The tool metadata does not set `ovid_scriptable` to `False`.

A tool that a script can call is also a direct tool. The model sees it as a tool, and the `run_code` catalog in the instructions lists its name as a Python function.

### The catalog and `api`

The catalog is a short instruction block. It does not contain signatures, descriptions or result types. It contains:

- The rules for function calls in a script.
- The names of the functions that are also direct tools. The model already knows their arguments from the direct tools.
- The names of the functions that have no direct tool, grouped by MCP server.

The sandbox has one more function, `api`. It returns the signature, the description and the result types of one function as a string. The model uses `api` before it calls a function that has no direct tool, or when it must know the shape of a result:

```python
api(name='lookup')
```

- `api` works for each function that the script can call in the current step.
- `api` is synchronous, so the script calls it without `await`.
- An unknown name fails the call. The error lists the valid names, and the script can catch it.
- `api` is not a direct tool.
- An `api` call is a tool call from a script. It counts against `max_tool_calls`, and the tool hooks, the run journal and the events include it.
- When the agent has a tool with the name `api`, that tool keeps its name. The lookup function then gets the name `api2`, or the next free number, and the catalog shows that name.

The sandbox checks the types of the first script in a session against the full signatures. A wrong argument thus gives a type error, also without an `api` call.

### Keep a tool out of scripts

Set `scriptable = False` on a tool class:

```python
class AskTool(BaseTool[AppDependencies, AskArgs, ToolResult]):
    id = 'ask'
    effect = ToolEffect(kind='read', replay='safe')
    scriptable = False
```

Set `scriptable = False` on a tool that waits for the user, on a tool that returns content that the model must see itself, and on a tool that starts, inspects or controls an agent run. The child-run tools `task`, `task_status`, `task_collect` and `task_cancel` set it.

### MCP tools for scripts only

Set `exposure='code'` on an `MCPServerConfig`. The server tools are then callable only from a script. They are not direct tools, and their effect does not matter. Without code mode, the tools are direct tools.

A `code` server is not deferred. Its functions are in the `run_code` catalog from the first request. The catalog is an instruction block that Pydantic AI appends to the history when it changes, so the cached prompt prefix stays the same. To defer a server, set `exposure='deferred'`. A deferred tool joins the catalog after `load_capability` or a tool search reveals it.

## How a script runs

The script runs in the Monty sandbox in a `monty` worker process. The worker stops when the agent run ends.

Each tool call from a script goes through the same path as a direct call:

- Tool hooks run. A `Deny` decision fails only that call. The script gets the error at the call.
- The run journal records the call. Its `parent_tool_call_id` is the `run_code` call ID.
- Approval answerers and usage limits apply.

A script gets each tool result in full. Only the `run_code` result goes through `ToolOutputLimitsCapability`, so a long script result is saved as an `artifact://` file with a preview.

## Structured script results

A direct tool result is text for the model, for example lines with Hashline tags. A script needs data with a known shape. Set `script_result_type` on a tool class to a `BaseModel` subclass, and return a dump of that model when `context.script_call` is `True`:

```python
class LookupResult(BaseModel):
    key: str
    lines: list[int]


class LookupTool(BaseTool[AppDependencies, LookupArgs, ToolResult]):
    id = 'lookup'
    effect = ToolEffect(kind='read', replay='safe')
    script_result_type = LookupResult

    async def execute(self, context: ToolExecutionContext[AppDependencies], arguments: LookupArgs) -> ToolResult:
        result = LookupResult(key=arguments.key, lines=[3, 8])
        if context.script_call:
            return ToolResult(content=result.model_dump(mode='json'))

        return ToolResult(content=f'{result.key}: lines 3 and 8')
```

- `context.script_call` is `True` only for a tool call from a script.
- `api` shows the model and its nested models as `TypedDict` classes, and the function returns the model type. The script gets a `dict` with that shape.
- A tool without `script_result_type` shows the return type `Any`. The script gets the `content` of its result.
- The provider never gets the schema. Pydantic AI sends no return schema without an opt-in.

The `read` tool gives a script a `ReadScriptResult` with `path`, `text`, `offset`, `total` and `truncated`. `offset` is the first line, page or row of `text`. A script read fails with a tool error when the result is an image or another returned file, and the error tells the model to call `read` directly. A read error, such as a missing file, also fails the call, so the script gets an exception.

## Monty limits

Monty runs a subset of Python:

- The script can import only these standard library modules: `sys`, `typing`, `asyncio`, `math`, `json`, `re`, `unicodedata`, `datetime`, `time`, `random`, `os`, `pathlib`, `collections`, `itertools`, `functools`, `dataclasses`, `copy`, `base64`, `binascii`, `bisect`, `csv`, `decimal`, `fnmatch`, `hashlib`, `os.path`, `tomllib`, `annotationlib`, `colorsys`, `keyword`, `stat` and `statistics`.
- Other modules are not available. For example, `textwrap` is not available.
- The script cannot use third-party libraries.
- The script has no file system, no environment variables and no clock. Use the tools to read files.
- The script cannot use `import *`.
- `asyncio.gather` accepts only positional awaitables. Other task APIs are not available.

The sandbox keeps its variables between `run_code` calls in one agent run. The argument `restart: true` starts a new session.

## Results and failures

A script returns the value of its last expression. The `run_code` result metadata has the key `ovid_code_calls`. It lists each tool call of the script in start order:

| Key | Value |
| --- | --- |
| `tool_call_id` | The ID of the call, `<run_code call ID>__<n>`. |
| `tool_name` | The tool name. |
| `arguments` | The arguments. Each string is cut to 2,000 characters. |
| `outcome` | `succeeded`, `failed`, `denied` or `not_finished`. |
| `error` | The error or denial message, cut to 500 characters, or `None`. |

A script that fails gives the model a retry or a failed result. The text ends with the tool calls that the script started:

```text
Tool calls made before the failure:
- read: succeeded
- grep: failed
```

After a time limit, a memory limit or a tool call limit, the sandbox text lists the started calls itself. Ovid Core then adds no second list.

## Events

Each tool call from a script sends two `CapabilityEvent` values to the run stream. The first has the state `started`. The second has the state `succeeded`, `failed` or `denied`.

| Field | Value |
| --- | --- |
| `event` | `code_mode.call` |
| `tool_call_id` | The `run_code` call ID. |
| `tool_name` | `run_code` |
| `payload` | `{'nested_tool_call_id': str, 'tool_name': str, 'state': str, 'error': str \| None}` |

A tool call from a script sends no `ToolCallEvent` and no `ToolResultEvent`.

## Known gaps

- A call that the run cancels sends no end event. Its outcome in `ovid_code_calls` is `not_finished`.
- An MCP tool without an output schema shows the return type `Any` in the `api` result. Pydantic AI Harness then shows a `CodeModeReturnSchemaWarning`.
