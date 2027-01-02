<p align="center">
<a href="https://ovid.ezygang.digital/core/">
    <img src="https://raw.githubusercontent.com/EzyGang/ovid-core/main/docs/images/header.svg" alt="Ovid Core: typed building blocks for AI agents in Python">
</a>
</p>
<p align="center">
<a href="https://github.com/EzyGang/ovid-core/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
<a href="https://pypi.org/project/ovid-core/"><img src="https://img.shields.io/pypi/v/ovid-core" alt="Version on PyPI"></a>
<a href="https://pypi.org/project/ovid-core/"><img src="https://img.shields.io/pypi/dm/ovid-core" alt="Downloads from PyPI"></a>
<a href="https://pypi.org/project/ovid-core/"><img src="https://img.shields.io/pypi/pyversions/ovid-core.svg?color=%2334D058" alt="Supported Python versions"></a>
<a href="https://github.com/EzyGang/ovid-core/actions/workflows/ci.yml"><img src="https://github.com/EzyGang/ovid-core/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
</p>

---

**Ovid Core** is a typed Python library for applications that contain AI agents. You define an agent once, and then use it in a script, a worker, a web service, or a desktop application.

[Pydantic AI](https://ai.pydantic.dev/) runs the model calls and the agent loop.
Ovid Core adds the parts that an application needs around it: **model routes**, **permissions**, **storage**, **child agents** and **servers**.

**Documentation**: https://ovid.ezygang.digital/core/  
**Source Code**: https://github.com/EzyGang/ovid-core  
**Complete Example**: [Build a coding agent](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/build-a-coding-agent.md), from an empty folder to a complete agent

> The project is alpha software. Before version 1.0, a minor release can change the public API.

---

## Table of Contents

- [Why Ovid Core?](#why-ovid-core)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Core Features](#core-features)
  - [Agents and Model Routes](#agents-and-model-routes)
  - [Tools and Approvals](#tools-and-approvals)
  - [Permissions](#permissions)
  - [Conversation Storage](#conversation-storage)
  - [Child Agents](#child-agents)
  - [Servers](#servers)
  - [Plugins](#plugins)
  - [Tests without a Provider](#tests-without-a-provider)
- [More Features](#more-features)
- [API Quick Reference](#api-quick-reference)
- [Ovid Packages](#ovid-packages)
- [Status and Support](#status-and-support)
- [Contributing](#contributing)
- [License](#license)

---

## Why Ovid Core?

Pydantic AI is a good choice for a small agent in one process, and you can use it directly.
Use Ovid Core when several parts of an application share an agent, for example a service, a database and a user interface.

**🧩 One Definition** — The same agent runs in a script, behind HTTP, or as a child of another agent.

**🔀 Models from Configuration** — Your code uses a name. The configuration selects the provider, the model and the fallbacks.

**📦 Stable Data** — Messages, events and results are immutable models. You can store them and send them to other processes.

**🛡️ Control over Tools** — Approval modes, rules and restricted folders decide which tool calls run.

**🔌 Opt-in by Design** — The library starts no server and gives no tool to an agent by itself. Your application enables each part.

**✅ Typed and Tested** — The package has type annotations, and the CI enforces 100 % branch coverage.

| Feature | What it solves | Pydantic AI alone |
| --- | --- | --- |
| **Model routes** | Change a model or add a fallback without a code change | A model string or a provider object |
| **Messages and results** | Give other parts of the application a stable format | Pydantic AI runtime values |
| **Tool control** | Decide with modes, rules, restricted folders and hooks | Approval for each tool |
| **Usage limits** | Share one budget between an agent and its child agents | One run |
| **Storage** | Keep conversations with store protocols, a codec and a test suite for your store | Your own conversion |
| **Servers** | Serve an agent over HTTP, SSE, stdio or AG-UI | Your own server |

Your application keeps the decisions about authentication, secrets, databases, deployment and network policy.

[Full comparison →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/why-ovid-core.md)

---

## Installation

Ovid Core needs Python 3.14 or newer and runs on Linux, macOS and Windows.

```bash
pip install ovid-core
# or
uv add ovid-core
# or
poetry add ovid-core
```

The base package includes the clients of the common model providers, such as OpenAI, Anthropic and Google.
Add an extra for each optional part, for example `uv add 'ovid-core[server]'`:

| Extra | Adds |
| --- | --- |
| `ovid-core[server]` | The HTTP and SSE server |
| `ovid-core[server-ag-ui]` | The AG-UI server |
| `ovid-core[web-search]` | A local web search |
| `ovid-core[web-fetch]` | A local web fetch |
| `ovid-core[images]` | The image reader of the `read` tool |

---

## Quick Start

First set the API key of your model provider, for OpenAI with `export OPENAI_API_KEY='...'`.
On Windows PowerShell, use `$env:OPENAI_API_KEY = '...'`.
Then save this program as `quickstart.py`. It gives an agent one tool and asks a question:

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


config = OvidConfig(models={'primary': ModelConfig(provider='openai', model='gpt-6.1-sol')})
factory = AgentFactory(config=config)
definition = AgentDefinition[None, str](
    model=ModelRef(name='primary'),
    deps_type=type(None),
    output_type=str,
    instructions=('Answer in one sentence.',),
    tools=(WeatherTool(),),
)


async def main() -> None:
    agent = await factory.build(definition)
    result = await agent.run('Do I need an umbrella in Oslo?', deps=None)

    # A run that waits for an approval returns a DeferredRunResult.
    assert isinstance(result, RunResult)
    print(result.output)
    print(result.usage.total_tokens)


if __name__ == '__main__':
    asyncio.run(main())
```

Run it with `uv run python quickstart.py`. To use another provider, change `provider` and `model`, and set the key of that provider.

📖 **[Getting started →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/getting-started.md)**  
📖 **[API Reference →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/index.md)**

---

## Core Features

The examples in this section continue the quick start, in this order.
Put the imports, the classes and the functions at the top of the file, and the other lines at the end of `main`.

### Agents and Model Routes

An agent has typed dependencies and a typed output, here a `bool`. A Pydantic model works too. A route names several models. When a model fails, the request can move to the next one.

```python
from ovid_core.config import RouteConfig
from ovid_core.routing import ModelRouteRef

main_model = ModelConfig(provider='anthropic', model='claude-sonnet-5-5')
models = {'main': main_model, 'backup': config.models['primary']}
routes = {'answering': RouteConfig(models=('main', 'backup'))}
checker = await AgentFactory(config=OvidConfig(models=models, routes=routes)).build(
    AgentDefinition[None, bool](
        model=ModelRouteRef(name='answering'), deps_type=type(None), output_type=bool, tools=(WeatherTool(),)
    )
)
needs_umbrella = await checker.run('Do I need an umbrella in Oslo?', deps=None)
```

[Full agent guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/build-an-agent.md)

### Tools and Approvals

A tool has typed arguments, a timeout and an approval setting. A run that needs an approval stops and returns the open calls, so the user can answer later.

```python
from dataclasses import replace

from ovid_core.runtime import DeferredRunResult
from ovid_core.tools import ToolApproval, ToolCallApproved

careful = await factory.build(replace(definition, tool_approval=ToolApproval(required=True)))
result = await careful.run('Do I need an umbrella in Oslo?', deps=None)
while isinstance(result, DeferredRunResult):
    for call in result.requests.calls:
        print('Approved:', call.tool_name, call.arguments)
    resume = result.requests.resume({call.tool_call_id: ToolCallApproved() for call in result.requests.calls})
    result = await careful.run(None, resume=resume, deps=None, messages=result.history or result.messages)
```

[Full tool guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/extend-an-agent.md)

### Permissions

A policy decides for each tool call: it runs, the user answers it, or it is denied. A policy prevents accidents and is not a sandbox.

```python
from pathlib import Path

from ovid_core.permissions import PermissionPolicy, PermissionRule

rules = (PermissionRule(tool='get_weather', verdict='allow'), PermissionRule(path='*.lock', verdict='deny'))
policy = PermissionPolicy(workspace=Path.cwd(), mode='ask', rules=rules, restricted_folders=('~/.ssh',))
guarded = await factory.build(replace(definition, permissions=policy))
```

[Full permission guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/control-permissions.md)

### Conversation Storage

A store keeps the messages of a conversation. `InMemoryConversationStore` is for tests and small tools. The guide shows a SQLite store with branches and recovery after a crash.

```python
from ovid_core import InMemoryConversationStore
from ovid_core.runtime import ConversationId

store = InMemoryConversationStore()
conversation_id = ConversationId.new()
first = await agent.run('I live in Oslo.', deps=None, conversation_id=conversation_id)
await store.append(conversation_id, first.messages)
history = await store.load(conversation_id)
second = await agent.run('Where do I live?', deps=None, conversation_id=conversation_id, messages=history)
```

[Full storage guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/persistence.md)

### Child Agents

`ChildRunCapability` gives an agent the tool `task`, which starts a child agent in its own conversation. Child agents can also work in the background.

```python
from ovid_core.child_runs import ChildProfile, ChildRunCapability

weather = ChildProfile(name='weather', description='Answers questions about the weather.', agent=agent)
children = ChildRunCapability[None](profiles=(weather,), store_for=lambda _: store)
planner = await factory.build(replace(definition, tools=(), capabilities=(children,)))
```

[Full child agent guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/child_runs.md)

### Servers

One registration serves an agent over HTTP with SSE, AG-UI, or stdio. This example needs `ovid-core[server]` and a token in the variable `WEATHER_TOKEN`.

```python
import os

from ovid_core.server import AgentRegistration, AuthorizationResult, RequestContext, create_agent_app


async def authorize(context: RequestContext, agent_id: str) -> AuthorizationResult:
    allowed = context.get_header('authorization') == f'Bearer {os.environ["WEATHER_TOKEN"]}'
    return AuthorizationResult(allowed=allowed, principal='owner')


registration = AgentRegistration(id='weather', description='Answers weather questions.', agent=agent)
app = create_agent_app(agents=(registration,), authorize=authorize, store=store)
```

`app` is an ASGI application, and `ovid_core.server.serve` runs it with Uvicorn.

[Full server guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/embed-agents.md)

### Plugins

A plugin is a Python package that adds tools, skills or file formats. A plugin runs only when the configuration names it. This example uses `ovid-ext-documents`, which reads PDF and Office files.

```python
from ovid_core.config import PluginConfig
from ovid_core.plugins import PluginHost, discover_plugins

extended = OvidConfig(models=config.models, plugins={'documents': PluginConfig()})
async with PluginHost.activate(extended, discover_plugins()) as plugins:
    extended_factory = AgentFactory(config=extended, content_formats=plugins.content_formats)
```

[Full plugin guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/plugins.md)

### Tests without a Provider

`ScriptedModel` answers each model request with the next step of your script. A test needs no network and no API key.

```python
from ovid_core.testing import ScriptedModel

model = ScriptedModel(('get_weather', {'city': 'Oslo'}), 'Yes, it rains.')
tested = await AgentFactory(config=config, model_factory=model).build(definition)
answer = await tested.run('Do I need an umbrella in Oslo?', deps=None)
```

[Full test guide →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/test-an-agent.md)

---

## More Features

| Feature | Guide |
| --- | --- |
| Hooks, Agent Skills, MCP servers and dynamic instructions | [Extend an agent](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/extend-an-agent.md) |
| One `read` tool for files, URLs and your own resources | [Read resources](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/read-resources.md) |
| Python scripts that call the tools of an agent | [Run tools from code](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/code-mode.md) |
| Messages between agents | [Use Relay](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/use-relay.md) |
| A task list with phases | [Track work with Todo](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/use-todos.md) |
| Summaries and pruning for long conversations | [Compaction](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/compaction.md) |
| OpenTelemetry traces | [Observe agents](https://github.com/EzyGang/ovid-core/blob/main/docs/content/guides/observability.md) |
| Capabilities of Pydantic AI and Pydantic AI Harness in an Ovid agent | [Capability passthrough](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/extensions.md#pydantic-ai-capability-passthrough) |

---

## API Quick Reference

| Name | Module | Purpose |
| --- | --- | --- |
| `OvidConfig` | `ovid_core.config` | Models, routes, MCP servers, plugins and limits |
| `AgentDefinition[Deps, Output]` | `ovid_core` | Model, types, instructions, tools, capabilities and policy of an agent |
| `AgentFactory(config=...)` | `ovid_core` | Build agents with `await factory.build(definition)` |
| `agent.run(prompt, deps=...)` | `ovid_core` | Run an agent and return a `RunResult` or a `DeferredRunResult` |
| `agent.stream(prompt, deps=...)` | `ovid_core` | Run an agent and read its typed events |
| `BaseTool[Deps, Args, Result]` | `ovid_core.tools` | One tool with typed arguments |
| `PermissionPolicy` | `ovid_core.permissions` | Approval mode, rules and restricted folders |
| `ConversationStore` | `ovid_core` | The protocol for your own store |
| `ChildRunCapability` | `ovid_core.child_runs` | Child agents through the tool `task` |
| `create_agent_app`, `create_ag_ui_app`, `create_stdio_server` | `ovid_core.server` | The servers |
| `PluginHost` | `ovid_core.plugins` | Load the plugins of the configuration |
| `ScriptedModel` | `ovid_core.testing` | A model for tests |

[Full API reference →](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/index.md)

---

## Ovid Packages

| Package | Content | Needs |
| --- | --- | --- |
| [`ovid-core`](https://github.com/EzyGang/ovid-core) | Agents, models, tools, permissions, storage and servers | Python 3.14 |
| [`ovid-native`](https://github.com/EzyGang/ovid-native) | File, search, shell and undo tools, written in Rust | `ovid-core` with the same minor version |
| [`ovid-extensions`](https://github.com/EzyGang/ovid-extensions) | Plugins: `documents`, `lsp` and `github` | `ovid-core` 0.3.1 or newer |

`ovid-core` works alone. The other packages are optional.

## Status and Support

The project is alpha software.
Pin the minor version in your project, and read the [release notes](https://github.com/EzyGang/ovid-core/releases) before an update.
A plugin uses the [plugin API v1](https://github.com/EzyGang/ovid-core/blob/main/docs/content/api/plugins.md#plugin-api-v1), which stays compatible across releases.

- Ask a question or report a bug in the [issues](https://github.com/EzyGang/ovid-core/issues).
- Report a vulnerability in private, as the [security policy](https://github.com/EzyGang/ovid-core/blob/main/SECURITY.md) describes.

## Contributing

To contribute, first discuss a large change in the [issues](https://github.com/EzyGang/ovid-core/issues), and then open a pull request.
[CONTRIBUTING.md](https://github.com/EzyGang/ovid-core/blob/main/CONTRIBUTING.md) describes the setup and the checks.
The [code of conduct](https://github.com/EzyGang/ovid-core/blob/main/CODE_OF_CONDUCT.md) applies to all contributions.

## License

This project has the MIT License. See the [LICENSE](https://github.com/EzyGang/ovid-core/blob/main/LICENSE) file for details.
