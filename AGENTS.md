# Repository Guidelines

## Project

`ovid-core` is the shared Python library for Ovid applications. It owns stable contracts for configuration, model routing, agents, messages, results, usage, tools, capabilities, storage, and transports.

Pydantic AI runs model calls, the agent loop, tools, streaming, and provider integrations. Ovid Core wraps that runtime with Ovid-owned types. It does not fork or replace Pydantic AI.

Installing this package does not start a server or add tools to an agent. Applications enable each optional feature.

## Architecture and dependency rules

Use this dependency direction:

```text
Ovid application
      |
      v
ovid_core public contracts
      |
      v
ovid_core.adapters.pydantic_ai
      |
      v
Pydantic AI and provider SDKs
```

Place code according to ownership:

- Put stable application-facing values and protocols in their domain module under `ovid_core`.
- Put Pydantic AI and provider runtime types only in `ovid_core.adapters.pydantic_ai`.
- Put Starlette-specific delivery code in `ovid_core.adapters.starlette`.
- Put transport-neutral server contracts in `ovid_core.server`.
- Keep configuration loading independent of transports, providers, and application source discovery.
- Put a mechanism that another agent builder could use in a library, also when only one application uses it now. Put it in `ovid-native` when it works on files or in a shell.
- Take each choice of an application as a parameter. A default must not weaken safety.
- Define the protocol of a store in core. The application owns the store. A ready-made store is optional and replaceable.
- Core owns the permission engine. It decides from the rules, the grants and the folders that the application passes. A call that does not declare its access is unknown and never harmless.
- Keep the choices of the application in the application. This includes config precedence, secret discovery, prompts, tool selection, approval modes, rule contents, project trust, stored grants, server authorization, storage policy, deployment, and UI behavior.
- Keep `ovid-native` optional. `ovid-core` must never import or depend on it.

Adapters translate values at the boundary.
They must not define a second copy of a domain contract.
Pass dependencies through typed parameters.
Do not add service locators, hidden singletons, or mutable global configuration.

## Folder structure

The repository follows this layout:

```text
src/
├── ovid_core/
│   ├── <domain>/                 Domain models, protocols, and behavior
│   ├── adapters/
│   │   ├── pydantic_ai/          Pydantic AI compatibility boundary
│   │   └── starlette/            Starlette delivery code
│   ├── server/                   Transport-neutral server contracts
│   ├── testing/                  Scripted model, stdio client, and store suites for applications
│   ├── *.py                      Contracts that several domains use, for example agents and errors
│   └── __init__.py               Deliberate high-level public exports
└── tests/
    ├── <domain>/                 Domain tests
    ├── documentation/            Tests of the code blocks in README.md and docs/content
    ├── support/                  Shared test helpers, and type checks of the public API
    └── test_*.py                 Cross-domain contract tests
docs/
├── content/                      User documentation of ovid-core and ovid-native
└── zensical.toml                 Navigation and settings of the documentation site
vulture/whitelist.txt             Intentional public code reported as unused
pyproject.toml                    Package, task, lint, type, and test settings
uv.lock                           Generated dependency lock
```

A domain should keep related code together. For example:

```text
src/ovid_core/relay/
├── models.py
├── contracts.py
├── connection.py
├── memory.py
├── capability.py
├── tools.py
└── errors.py
```

Do not create generic `schemas`, `dto`, `interfaces`, `utils`, or `helpers` packages. Add a shared module only after more than one domain needs the same behavior.

Generated files belong in `.venv/`, `dist/`, coverage output, or caches. Do not edit or commit them.

## Development commands

Run commands from the repository root:

| Command | Effect |
| --- | --- |
| `uv sync` | Install the locked dependencies |
| `uv run task ruff` | Format the code and apply the lint fixes |
| `uv run task checks` | Run the static quality gates: Ruff lint, ty, Vulture, and Aposlop |
| `uv run task tests` | Run all tests with the coverage check |
| `uv run pytest --no-cov <path>` | Run some tests without the coverage check |
| `uv run task docs-build` | Build the documentation in strict mode |
| `uv run task docs-run` | Serve the documentation locally |
| `uv build` | Build the wheel and the source distribution |

uv generates `uv.lock`.
Update it with uv after changing dependencies.
Never edit it by hand.

A push to `main` that changes `docs/**` runs the "Documentation artifact" workflow. It attaches the built site to the GitHub release `documentation-site`, and https://ovid.ezygang.digital/core/ serves that archive.

## Release process

1. Put the release changes on an `rc/<version>` branch, including the `version` bump in `pyproject.toml`.
2. Run `uv run python -m tests.support.plugin_api_description` on that branch after the bump. The command writes `src/tests/plugin_api_v1.json`, the stored description of the plugin API, again for the released version.
3. Check the diff of that file before you commit it. New members can appear, but a member that disappears is a break of the plugin API.
4. The owner tags `v<version>` on that branch and creates the GitHub release of the tag. Its notes are the changelog.
5. The owner runs the manual "Build and Publish" workflow on the tag. It publishes to PyPI and attaches the files to the GitHub release.
6. Merge the `rc/<version>` branch into `main`.

## Python rules

### Types and models

- Target Python 3.14. Use current generic syntax instead of `TypeVar` or `ParamSpec` declarations.
- Annotate every parameter and return value. Parameterize every collection.
- Use a precise type when possible. Use `Any` when the value is truly dynamic. Do not use `object` as a substitute.
- Do not silence ty. Fix the type model or report the blocker.
- Public structured DTOs inherit `ovid_core.models.BaseModel`. UUID-like root values inherit `BaseRootModel`.
- Use Pydantic models for validated data. Use plain classes for factories, routers, resolvers, clients, stores, and other stateful services.
- Return typed models for complex results. Do not return unstructured dictionaries or lists of dictionaries.

### Naming and imports

- Use `snake_case` for modules, functions, and variables. Use `PascalCase` for types.
- Start each function and method name with a verb that says what it does, such as `get_`, `build_` or `parse_`. Use `is_`, `has_`, `can_` or `should_` for boolean queries.
- Name a hook method `handle_<event>`, for example `handle_before_tool` or `handle_session_start`. Do not use `before_*`, `after_*` or `on_*` names.
- Keep these names: dunder methods, properties, pytest fixtures, test functions, `new`, `from_*` and `with_*` constructors, and methods whose name a third-party base class or protocol sets.
- Ruff controls formatting: 120-column lines, four spaces, single quotes, and sorted imports.
- Use keyword arguments when a call passes several values.
- Use f-strings for interpolation. Do not use `.format()`, `%` formatting, or string concatenation for templates.
- Avoid local imports. Break import cycles by changing module boundaries first.
- Keep public exports deliberate. `ovid_core.__init__` exposes only stable high-level contracts. Domain modules own the full API.

### Boundaries and safety

- Domain modules use Ovid-owned values. Pydantic AI and provider runtime types stay inside adapters.
- Map validated fields directly at adapter boundaries. Do not add parallel wrapper hierarchies without a current contract.
- Every Ovid-owned structured payload is a typed model, including persisted records and private HTTP bodies.
- Serialize JSON request models once with `model_dump_json()` and pass them through HTTPX `content=` with the JSON content type. Use `data=` only for explicit form requests.
- Keep imports free of network calls, authentication, file discovery, and other environment-dependent work.
- Use async for provider, tool, HTTP, and stdio I/O. Do not block the event loop.
- Raise narrow exceptions and preserve causes. Remove a cause only when it could expose a secret, header, credential, or signed URL.
- Never place resolved credentials in configuration, DTOs, logs, exceptions, or serialized data. Resolvers return `SecretStr`.

### Code shape

- Keep functions within 40 lines and files within 250 lines unless the behavior cannot be split cleanly.
- Use guard clauses and shallow indentation.
- Separate setup, decisions, side effects, and return values with blank lines.
- Add an abstraction only when it removes real duplication or isolates a required boundary.
- Delete speculative options, wrappers, branches, and extension points. A public library part that another agent builder can use is not speculative when a test or an example uses it without `ovid-code`.
- Add comments or docstrings only when a critical rule is not clear from names and types.

## Domain contracts

### Configuration and credentials

- Core accepts one final `OvidConfig`.
- Applications own config file discovery, environment mapping, precedence, merging, and profile selection.
- Run persisted configuration through `migrate_config` before validation. Applications provide migrations explicitly.
- Configuration stores credential references, not secret values.
- Keep OAuth tokens out of configuration, logs, result metadata, and application transport data.

### Models and routing

- Store `provider` and `model` separately. Join them only in the Pydantic AI model adapter.
- `get_known_models()` may expose the upstream catalog, but unknown future provider/model pairs remain valid until construction.
- Provider retries finish inside one route candidate. Ovid fallback moves to the next candidate only after an eligible final failure.
- The compiler wraps each candidate with its concurrency limit before it compiles fallback.
- Keep the undocumented ChatGPT subscription backend isolated from normal providers. Do not hard-code its prompts, claim another client identity, or fall back to API-key billing.

### Capabilities, MCP, and Skills

- Add provider behavior only through explicit capabilities. Do not imitate provider-native features with Ovid tools.
- MCP configuration uses typed stdio or HTTP definitions and credential references. Pydantic AI and FastMCP own transport lifecycles.
- Agent Skills use the official `pydantic-ai-harness` `Skills` capability with explicit trusted directories.
- Do not search for skills implicitly, parse `SKILL.md` separately, execute skill scripts, or hide filesystem trust policy in core.
- `AgentDefinition.tool_approval` can override every Ovid tool approval value for one agent.
- A `None` override keeps each tool default. A supplied `ToolApproval` replaces every Ovid tool default.
- The override does not change tools from a Pydantic AI capability passthrough.

### Plugin API

The table in `docs/content/api/plugins.md` lists the names of the plugin API v1, and `src/tests/support/plugin_api.py` contains the same list.

- Make only compatible changes to these names. The rules are in the "Plugin API v1" section of that page.
- `src/tests/test_plugin_api.py` compares the code with the last released description. It does not see a changed type or a changed behavior, so check these yourself.
- A break needs a new entry point group, `ovid_core.plugins.v2`.
- Code that keeps an old plugin working is permitted for the plugin API and for services that plugins use. It is not permitted in other code.

### Usage and observability

- Normalize all usage reported by Pydantic AI. Do not invent usage for failed attempts that report none.
- Child usage trackers keep a local ledger and forward each delta to the parent once.
- Check aggregate limits before model calls and tool calls, and after usage updates.
- Pydantic AI owns OpenTelemetry instrumentation. Core maps `ObservabilityConfig` to upstream settings.
- Keep prompt and completion content disabled unless the application sets `include_content=True`.

### Servers and persistence

- Server factories accept constructed, registered agents and explicit authorization and dependency callbacks.
- Server conversation history is authoritative. Client prompts, approvals, tools, files, and protocol state do not grant permission.
- Native HTTP and SSE use Ovid events. AG-UI delegates protocol work to Pydantic AI. Stdio uses versioned newline-delimited JSON and Ovid events.
- Core defines no slash syntax, agent catalog, ACP, coding RPC, or UI. A default prompt is permitted only when the application can replace it.
- The only built-in server commands are the conversation tree operations `conversation-tree`, `conversation-branch` and `conversation-fork`. The server adds them only when the store is a `ConversationTreeStore`. Core can supply builders for more commands. The application registers each of them.
- Applications own durable storage and session policy through the conversation store protocol.

## Testing and validation

Tests must protect observable contracts: success, failure, boundaries, serialization, cancellation, cleanup, and async transitions.

Use the `mocker: MockerFixture` fixture for every double, patch, spy, or environment change. Do not use `unittest.mock`, `monkeypatch`, or another mocking helper.

Before reporting work complete, run:

```bash
uv run ruff format --check ./src/ovid_core ./src/tests
uv run ruff check ./src/ovid_core ./src/tests
uv run task checks
uv run task tests
uv run task docs-build
uv build
```

The Python integration layer requires 100% branch coverage. Do not weaken checks or thresholds. If a repository problem blocks a check, report the exact blocker.

### Aposlop

Aposlop finds duplicate code, high complexity, and long files. `uv run task checks` includes it, and `uv run task aposlop` runs it alone.

- The task runs `uvx aposlop@latest`, so local runs and CI always use the newest release, even when an older Aposlop is installed as a uv tool.
- Inspect the findings with `uvx aposlop@latest . --format json`.
- Keep production duplicate, complexity, and file-length findings at zero without adding unreviewed ignores or weakening the policy.
- The skills in `.agents/skills/aposlop*` describe how to change code, change tests, and resolve a finding.

## Output

Use ASD-STE100 Issue 9 as the writing guide.

- Use one term for one meaning. Keep API names and necessary technical nouns exact.
- Use active voice unless the actor is unknown.
- Limit descriptive sentences to 25 words.
- Limit procedural sentences to 20 words and one instruction.
- Write each complete sentence on one Markdown line. Do not wrap a sentence manually.
- Use a vertical list when one sentence contains many items or actions.
- Give information in a general-to-specific order.
- Keep examples small and make each prerequisite explicit.
- Do not use contractions or semicolons.
- Use no more than six sentences in one paragraph.
- Write for readers who do not know this conversation.
- Do not include intermediate steps or breadcrumbs.
- Present final code, comments, and output without development history.
