<h1 align="center">Ovid Core</h1>

<p align="center">
  Typed building blocks for AI agents in Python applications.
</p>

<p align="center">
  <a href="https://pypi.org/project/ovid-core/"><img src="https://img.shields.io/pypi/v/ovid-core" alt="Version on PyPI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.14%2B-blue" alt="Python 3.14 or newer"></a>
  <a href="https://github.com/EzyGang/ovid-core/actions/workflows/ci.yml"><img src="https://github.com/EzyGang/ovid-core/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/EzyGang/ovid-core/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="MIT license"></a>
</p>

Ovid Core is a Python library for applications that contain AI agents.
You define an agent once, and then use it in a script, a worker, a web service, or a desktop application.

[Pydantic AI](https://ai.pydantic.dev/) runs the model calls and the agent loop.
Ovid Core adds the parts that an application needs around it:

- Typed agent definitions, and models that the configuration selects
- Messages, events and results that you can store and send to other processes
- Approvals and permission rules for tool calls
- Conversation storage, child agents and compaction
- Servers for HTTP, SSE, stdio and AG-UI

The library starts no server and gives no tool to an agent by itself. Your application enables each part.

**[Documentation](https://ovid.ezygang.digital/core/)** · **[Getting started](https://github.com/EzyGang/ovid-core/blob/main/docs/content/getting-started.md)** · **[Releases](https://github.com/EzyGang/ovid-core/releases)**

## When to use it

Use Pydantic AI directly for a small agent in one process.
Use Ovid Core when several parts of an application share an agent, for example a service, a database and a user interface.

| Need | Pydantic AI alone | With Ovid Core |
| --- | --- | --- |
| Model selection | A model string or a provider object | Names, aliases, routes and fallbacks in the configuration |
| Messages and results | Pydantic AI runtime values | Immutable models with a stable format |
| Tool control | Approval for each tool | Approval modes, rules, restricted folders and hooks |
| Usage limits | One run | One budget for an agent and its child agents |
| Storage | Your own conversion | Store protocols, a codec and a test suite for your store |
| Transports | Your own server | HTTP, SSE, stdio and AG-UI |

[Why Ovid Core](https://github.com/EzyGang/ovid-core/blob/main/docs/content/why-ovid-core.md) has the longer comparison.

## Installation

Ovid Core needs Python 3.14 or newer and runs on Linux, macOS and Windows.

```bash
uv add ovid-core
```

With pip, use `pip install ovid-core`.

The base package includes the clients of the common model providers, such as OpenAI, Anthropic and Google. Add an extra for each optional part:

| Extra | Adds |
| --- | --- |
| `ovid-core[server]` | The HTTP and SSE server |
| `ovid-core[server-ag-ui]` | The AG-UI server |
| `ovid-core[web-search]` | A local web search |
| `ovid-core[web-fetch]` | A local web fetch |
| `ovid-core[images]` | The image reader of the `read` tool |

## Quick start

Set the API key of your model provider. This example uses OpenAI:

```bash
export OPENAI_API_KEY='...'
```

On Windows PowerShell, use `$env:OPENAI_API_KEY = '...'`.

Save this program as `quickstart.py`. It gives an agent one tool and asks a question:

```python
import asyncio

from ovid_core import AgentDefinition, AgentFactory, BaseModel
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.routing import ModelRef
from ovid_core.runtime import RunResult
from ovid_core.tools import BaseTool, ToolExecutionContext, ToolResult


class WeatherArgs(BaseModel):
    city: str


class WeatherTool(BaseTool[None, WeatherArgs, ToolResult]):
    id = 'get_weather'
    description = 'Get the weather of a city.'
    args_type = WeatherArgs
    result_type = ToolResult

    async def execute(self, context: ToolExecutionContext[None], arguments: WeatherArgs) -> ToolResult:
        return ToolResult(content=f'{arguments.city}: rain, 12 degrees')


async def main() -> None:
    config = OvidConfig(models={'primary': ModelConfig(provider='openai', model='gpt-6.1-sol')})
    agent = await AgentFactory(config=config).build(
        AgentDefinition[None, str](
            model=ModelRef(name='primary'),
            deps_type=type(None),
            output_type=str,
            instructions=('Answer in one sentence.',),
            tools=(WeatherTool(),),
        )
    )

    result = await agent.run('Do I need an umbrella in Oslo?', deps=None)

    # A run that waits for an approval returns a DeferredRunResult.
    assert isinstance(result, RunResult)
    print(result.output)
    print(result.usage.total_tokens)


asyncio.run(main())
```

Run it:

```bash
uv run python quickstart.py
```

To use another provider, change `provider` and `model`, and set the key of that provider.
To try an agent without a provider, use the scripted model from [Test an agent](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/test-an-agent.md).

## Features

| Feature | Guide |
| --- | --- |
| Agents with typed dependencies and output, routes, limits and streaming | [Build an agent](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/build-an-agent.md) |
| Tools, hooks, Agent Skills, MCP servers and dynamic instructions | [Extend an agent](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/extend-an-agent.md) |
| Approval modes, rules and restricted folders | [Control permissions](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/control-permissions.md) |
| One `read` tool for files, URLs and your own resources | [Read resources](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/read-resources.md) |
| Python scripts that call the tools of an agent | [Run tools from code](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/code-mode.md) |
| Child agents, also in the background | [Child runs](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/child_runs.md) |
| Messages between agents | [Use Relay](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/use-relay.md) |
| A task list with phases | [Track work with Todo](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/use-todos.md) |
| Conversation stores, branches and recovery after a crash | [Persistence](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/persistence.md) |
| Summaries and pruning for long conversations | [Compaction](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/compaction.md) |
| HTTP, SSE, stdio and AG-UI servers | [Embed and expose agents](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/embed-agents.md) |
| OpenTelemetry traces | [Observe agents](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/observability.md) |
| Plugins from other packages | [Plugins](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/plugins.md) |
| Capabilities of Pydantic AI and Pydantic AI Harness in an Ovid agent | [Capability passthrough](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/extensions.md#pydantic-ai-capability-passthrough) |

[Build a coding agent](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/build-a-coding-agent.md) uses most of these parts, from an empty folder to a complete agent.

Your application keeps the decisions about authentication, secrets, databases, deployment and network policy.

## Ovid packages

| Package | Content | Needs |
| --- | --- | --- |
| [`ovid-core`](https://github.com/EzyGang/ovid-core) | Agents, models, tools, permissions, storage and servers | Python 3.14 |
| [`ovid-native`](https://github.com/EzyGang/ovid-native) | File, search, shell and undo tools, written in Rust | `ovid-core` with the same minor version |
| [`ovid-extensions`](https://github.com/EzyGang/ovid-extensions) | Plugins: `documents`, `lsp` and `github` | `ovid-core` 0.3.1 or newer |

`ovid-core` works alone. The other packages are optional.

## Status and support

The project is alpha software.
Before version 1.0, a minor release can change the public API.
Pin the minor version in your project, and read the [release notes](https://github.com/EzyGang/ovid-core/releases) before an update.

A plugin for Ovid Core uses the [plugin API v1](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/plugins.md#plugin-api-v1), which stays compatible across releases.

- Ask a question or report a bug in the [issues](https://github.com/EzyGang/ovid-core/issues).
- Report a vulnerability in private, as the [security policy](https://github.com/EzyGang/ovid-core/blob/main/SECURITY.md) describes.

## Contributing

[CONTRIBUTING.md](https://github.com/EzyGang/ovid-core/blob/main/CONTRIBUTING.md) describes the setup, the checks and the pull requests.
The [code of conduct](https://github.com/EzyGang/ovid-core/blob/main/CODE_OF_CONDUCT.md) applies to all contributions.

## License

Ovid Core has the [MIT License](https://github.com/EzyGang/ovid-core/blob/main/LICENSE).
