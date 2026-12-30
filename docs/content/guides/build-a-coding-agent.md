# Build a coding agent

This guide starts with an empty folder and ends with a coding agent for the terminal.
The agent uses only `ovid-core` and [`ovid-native`](../native/index.md).

At the end, your agent can do these tasks:

- Read, search, edit and write the files of a project.
- Run commands, also in the background.
- Ask you before it changes a file or runs a command, and undo its last changes.
- Give a question about the code to a second agent.
- Continue a conversation after a restart, and shorten it when it becomes too long.

Each step gives you a program that runs, and names the decisions that are yours.
The result is the example [`coding_agent`](https://github.com/EzyGang/ovid-native/tree/main/examples/coding_agent) of Ovid Native, and a small client for it.

## Before you start

You need Python 3.14, [uv](https://docs.astral.sh/uv/), `git`, and an API key of a model provider.
The guide uses OpenAI. Set the key in the environment, for example `OPENAI_API_KEY`.

Create the folders:

```bash
uv init my-agent --bare --python 3.14
cd my-agent
uv add ovid-native
mkdir coding_agent
touch coding_agent/__init__.py
```

A code block with a file name is a complete new file.
A block with `+` and `-` changes a file: add the lines with `+`, and remove the lines with `-`.
The other lines show the place, and `@@` separates two places in one file.

## 1. Ask a model

An `AgentDefinition` describes an agent, and an `AgentFactory` builds it:

```python title="coding_agent/agent.py"
from ovid_core.agents import AgentDefinition, AgentFactory, OvidAgent
from ovid_core.routing import ModelRef


async def build_agent(factory: AgentFactory) -> OvidAgent[None, str]:
    return await factory.build(
        AgentDefinition[None, str](
            model=ModelRef(name='main'),
            deps_type=type(None),
            output_type=str,
            instructions=('You are a coding agent. Run the tests of the project after a change.',),
        )
    )
```

This program sends one prompt:

```python title="ask.py"
import asyncio
import sys

from ovid_core.agents import AgentFactory
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.runtime import RunResult

from coding_agent.agent import build_agent


async def ask(prompt: str) -> None:
    config = OvidConfig(models={'main': ModelConfig(provider='openai', model='gpt-6.1-sol')})
    agent = await build_agent(AgentFactory(config=config))
    result = await agent.run(prompt, deps=None)
    assert isinstance(result, RunResult)
    print(result.output)


if __name__ == '__main__':
    asyncio.run(ask(sys.argv[1]))
```

```bash
uv run python ask.py "What can you do?"
```

**You decide:**

- The provider and the model. `main` is your own name for it, so the agent does not change when you select another model.
- The instructions. They are the largest part of the behavior of your agent.
- The limits of a run. The default `policy` of a definition stops a run after 50 model requests. [Build an agent](build-an-agent.md#5-define-policy-and-the-agent) shows how to change it.

## 2. Read and search the project

Tools come in groups, the capabilities. This step adds `read`, `glob` and `grep`:

```diff title="coding_agent/agent.py"
+import os
+
 from ovid_core.agents import AgentDefinition, AgentFactory, OvidAgent
+from ovid_core.read import ReadCapability
+from ovid_core.redaction import SecretRedactor
 from ovid_core.routing import ModelRef
+from ovid_core.services import AgentServices
+
+from ovid_native.files import WorkspaceFileReadsCapability
+from ovid_native.search import SearchCapability
+from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding
 
 
-async def build_agent(factory: AgentFactory) -> OvidAgent[None, str]:
+async def build_agent(
+    factory: AgentFactory,
+    *,
+    workspace: NativeWorkspaceSession,
+) -> OvidAgent[None, str]:
     return await factory.build(
@@
             instructions=('You are a coding agent. Run the tests of the project after a change.',),
+            capabilities=(
+                ReadCapability(),
+                SearchCapability(),
+                WorkspaceFileReadsCapability(),
+            ),
+            services=AgentServices((create_workspace_binding(workspace),)),
+            redactor=SecretRedactor.from_environment(os.environ),
         )
```

A `NativeWorkspaceSession` is the open project folder. All file tools of an agent share it:

```diff title="ask.py"
 import sys
+from pathlib import Path
 
@@
 from coding_agent.agent import build_agent
+from ovid_native.workspace.service import NativeWorkspaceSession
 
@@
     config = OvidConfig(models={'main': ModelConfig(provider='openai', model='gpt-6.1-sol')})
-    agent = await build_agent(AgentFactory(config=config))
-    result = await agent.run(prompt, deps=None)
+    async with NativeWorkspaceSession(root=Path.cwd()) as workspace:
+        agent = await build_agent(AgentFactory(config=config), workspace=workspace)
+        result = await agent.run(prompt, deps=None)
     assert isinstance(result, RunResult)
```

```bash
uv run python ask.py "Which files does this project have?"
```

**You decide:**

- What the agent can read. The `read` tool opens each file that your user account can open, also outside the project. `WorkspaceFileReadsCapability(only_workspace=True)` keeps the reads in the project. Use it when other people talk to the agent.
- Which secrets the agent hides. The redactor replaces the API keys of the model providers in all tool results. Give the names of your other secret variables to `extra_names`. A secret that it does not know goes to the provider.

[Safe workspace files](../native/files.md) and [Workspace search](../native/search.md) describe the tools.

## 3. Add a server and a client

The next steps need more than one prompt: an approval stops a run, and the answer continues it.
A server keeps the conversation for this, so your user interface only shows it.
The stdio server runs as a child process of its client, and needs no port and no login:

```python title="coding_agent/server.py"
from pathlib import Path

from ovid_core.agents import AgentFactory
from ovid_core.config import OvidConfig
from ovid_core.persistence import InMemoryConversationStore
from ovid_core.routing import ModelFactory
from ovid_core.server import AgentRegistration, allow_parent_process, create_stdio_server

from coding_agent.agent import build_agent
from ovid_native.workspace.service import NativeWorkspaceSession


async def serve(
    root: Path,
    *,
    config: OvidConfig,
    model_factory: ModelFactory | None = None,
) -> None:
    """Serve the agent for the project in `root` on stdin and stdout."""
    root = root.resolve()
    async with NativeWorkspaceSession(root=root) as workspace:
        agent = await build_agent(
            AgentFactory(config=config, model_factory=model_factory),
            workspace=workspace,
        )
        server = create_stdio_server(
            agents=(
                AgentRegistration(id='coding', description='Coding agent', agent=agent),
            ),
            authorize=allow_parent_process,
            store=InMemoryConversationStore(),
        )
        await server.run()
```

`model_factory` lets a test replace the provider, as step 12 shows.
The command line selects the model and the project:

```python title="coding_agent/__main__.py"
import argparse
import asyncio
from pathlib import Path

from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.errors import CredentialError, ModelResolutionError

from coding_agent.server import serve


def main() -> None:
    parser = argparse.ArgumentParser(prog='coding_agent', description='Serve a coding agent on stdin and stdout.')
    parser.add_argument('provider', help='for example openai. Its API key comes from the environment.')
    parser.add_argument('model', help='for example gpt-6.1-sol')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='the project folder')
    arguments = parser.parse_args()

    model = ModelConfig(provider=arguments.provider, model=arguments.model)
    config = OvidConfig(models={'main': model})
    try:
        asyncio.run(serve(arguments.root, config=config))
    except (CredentialError, ModelResolutionError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
```

The client starts the server, sends one JSON request for each prompt, and prints the answer.
It replaces `ask.py`:

```python title="client.py"
import asyncio
import sys
from asyncio.subprocess import PIPE, Process

from ovid_core.server import (
    AgentRunRequest,
    AgentRunResponse,
    StdioErrorResponse,
    StdioEventResponse,
    StdioRequest,
    StdioResponse,
    StdioRunRequest,
    StdioRunResultResponse,
)
from pydantic import TypeAdapter


async def send(server: Process, request: StdioRequest) -> StdioResponse:
    """Send one request, and return its result or its error."""
    assert server.stdin and server.stdout
    server.stdin.write(f'{request.model_dump_json()}\n'.encode())
    async for line in server.stdout:
        response = TypeAdapter(StdioResponse).validate_json(line)
        if not isinstance(response, StdioEventResponse):
            return response
    raise SystemExit('The server ended.')


async def run(server: Process, request: AgentRunRequest) -> AgentRunResponse | None:
    response = await send(server, StdioRunRequest(request_id='run', agent_id='coding', request=request))
    if isinstance(response, StdioRunResultResponse):
        return response.result
    if isinstance(response, StdioErrorResponse):
        print(response.error.message)
    return None


async def chat(server: Process) -> None:
    conversation_id = None
    while prompt := await asyncio.to_thread(input, '> '):
        result = await run(server, AgentRunRequest(prompt=prompt, conversation_id=conversation_id))
        if result:
            conversation_id = result.conversation_id
            print(result.output)


async def main() -> None:
    # One response is one line, and a long conversation needs more than the default limit of 64 KiB.
    server = await asyncio.create_subprocess_exec(
        sys.executable, '-m', 'coding_agent', *sys.argv[1:], stdin=PIPE, stdout=PIPE, limit=2**30
    )
    try:
        await chat(server)
    finally:
        await server.communicate()


if __name__ == '__main__':
    asyncio.run(main())
```

Remove the old program, and start the chat. An empty line ends it:

```bash
rm ask.py
uv run python client.py openai gpt-6.1-sol --root .
```

**You decide:**

- The interface. This client ignores the events of a run. A real one shows each text and each tool call when it arrives. The client can also be a program in another language.
- The transport. `create_agent_app` serves the same agent [over HTTP](embed-agents.md#pattern-3-native-http-and-sse).
- Who can use the server. `allow_parent_process` accepts each request on stdin. Read [what it checks](serve-a-local-application.md#know-what-the-authorization-checks) before you forward requests of other people.

[Servers and transports](../api/server.md) describes each request, event and error.

## 4. Edit files after an approval

`WorkspaceFilesCapability` replaces the capability that only reads, and adds the tools `write` and `edit`.
Both tools ask for approval by default.
`AskUserCapability` lets the model ask you a question:

```diff title="coding_agent/agent.py"
 from ovid_core.agents import AgentDefinition, AgentFactory, OvidAgent
+from ovid_core.capabilities import AskUserCapability
 from ovid_core.read import ReadCapability
@@
-from ovid_native.files import WorkspaceFileReadsCapability
+from ovid_native.files import WorkspaceFilesCapability
 from ovid_native.search import SearchCapability
@@
                 SearchCapability(),
-                WorkspaceFileReadsCapability(),
+                WorkspaceFilesCapability(),
+                AskUserCapability(),
             ),
```

A run that waits for you ends with `requests` in its result.
The client shows each request, and sends the answers as the next request of the conversation:

```diff title="client.py"
     StdioRunResultResponse,
 )
+from ovid_core.tools import (
+    DeferredToolAnswer,
+    DeferredToolRequests,
+    ToolCallApproved,
+    ToolCallDenied,
+    ToolCallReturned,
+)
 from pydantic import TypeAdapter
@@
+async def answer_calls(requests: DeferredToolRequests) -> dict[str, DeferredToolAnswer]:
+    answers: dict[str, DeferredToolAnswer] = {}
+    for call in requests.calls:
+        text = await asyncio.to_thread(input, f'{call.tool_name} {call.arguments}\nYour answer: ')
+        if call.kind == 'question':
+            answers[call.tool_call_id] = ToolCallReturned(value=text)
+        else:
+            answers[call.tool_call_id] = ToolCallApproved() if text == 'yes' else ToolCallDenied()
+    return answers
+
+
 async def chat(server: Process) -> None:
@@
         result = await run(server, AgentRunRequest(prompt=prompt, conversation_id=conversation_id))
+        while result and result.requests:
+            answers = await answer_calls(result.requests)
+            result = await run(server, AgentRunRequest(answers=answers, conversation_id=result.conversation_id))
         if result:
```

Ask the agent to create a file, and answer `yes`.

**You decide:**

- What the user sees before an approval. Show all arguments, because the user approves exactly these arguments.
- What a denial says. `ToolCallDenied(message=...)` gives the model a reason.
- The edit format. `NativeWorkspaceSession(edit_mode=...)` selects one of [four modes](../native/files.md#select-an-edit-mode), and models differ in how well they use each of them.

## 5. Keep the conversation

The memory store loses each conversation at the end of the server.
Copy the SQLite store of the example:

```bash
curl -fo coding_agent/store.py https://raw.githubusercontent.com/EzyGang/ovid-native/main/examples/coding_agent/store.py
```

`SqliteStore` implements the store protocols of Ovid Core. It also keeps the records for the undo of the next step.
[Durable implementation pattern](../api/persistence.md#durable-implementation-pattern) builds such a store and explains each protocol.

```diff title="coding_agent/server.py"
 from ovid_core.config import OvidConfig
-from ovid_core.persistence import InMemoryConversationStore
 from ovid_core.routing import ModelFactory
@@
 from coding_agent.agent import build_agent
+from coding_agent.store import SqliteStore
 from ovid_native.workspace.service import NativeWorkspaceSession
@@
     *,
+    state: Path,
     config: OvidConfig,
@@
-    """Serve the agent for the project in `root` on stdin and stdout."""
+    """Serve the agent for the project in `root` on stdin and stdout. `state` keeps what must survive a restart."""
     root = root.resolve()
+    store = SqliteStore(state / 'conversations.db')
     async with NativeWorkspaceSession(root=root) as workspace:
@@
             authorize=allow_parent_process,
-            store=InMemoryConversationStore(),
+            store=store,
         )
```

```diff title="coding_agent/__main__.py"
     parser.add_argument('--root', type=Path, default=Path.cwd(), help='the project folder')
+    parser.add_argument('--state', type=Path, default=Path.home() / '.coding-agent', help='conversations and snapshots')
     arguments = parser.parse_args()
@@
-        asyncio.run(serve(arguments.root, config=config))
+        asyncio.run(serve(arguments.root, state=arguments.state, config=config))
```

A client continues a conversation when it sends its `conversation_id`, also to a new server.
The client of this guide forgets the ID when it ends. Keep the ID in your user interface.

**You decide:**

- The database, and how long it keeps a conversation.
- The protection of the data. The file contains your prompts, the arguments and the results of the tools, and it is not encrypted.

## 6. Undo the last changes

`SnapshotHook` keeps the files of the project before and after each run that can change files.
`GitSnapshotStore` stores them in a Git repository of its own, so your project needs no commit.
An answer to an approval starts a new run, so one prompt can have several runs.
The undo reads the conversation in the store of step 5, and restores the files of all runs of the last prompt:

```diff title="coding_agent/agent.py"
 from ovid_native.search import SearchCapability
+from ovid_native.snapshots.hook import SnapshotHook
 from ovid_native.workspace.service import NativeWorkspaceSession, create_workspace_binding
@@
     workspace: NativeWorkspaceSession,
+    undo_hook: SnapshotHook[None],
 ) -> OvidAgent[None, str]:
@@
             ),
+            hooks=(undo_hook,),
             services=AgentServices((create_workspace_binding(workspace),)),
```

Register the same hook twice. The agent calls it before a tool, and the server calls it at the end of a run:

```diff title="coding_agent/server.py"
 from coding_agent.store import SqliteStore
+from ovid_native.snapshots.git import GitSnapshotStore
+from ovid_native.snapshots.hook import SnapshotHook
+from ovid_native.snapshots.undo import build_undo_command
 from ovid_native.workspace.service import NativeWorkspaceSession
@@
     store = SqliteStore(state / 'conversations.db')
+    snapshots = GitSnapshotStore(state / 'snapshots', excluded_folders=(state,))
+    undo_hook = SnapshotHook[None](store=snapshots, root=root, record=store.record_snapshot)
     async with NativeWorkspaceSession(root=root) as workspace:
@@
             workspace=workspace,
+            undo_hook=undo_hook,
         )
@@
-                AgentRegistration(id='coding', description='Coding agent', agent=agent),
+                AgentRegistration(id='coding', description='Coding agent', agent=agent, session_hooks=(undo_hook,)),
             ),
+            commands=(build_undo_command(undo_hook, store),),
             authorize=allow_parent_process,
```

The client sends the command when you type `/undo`:

```diff title="client.py"
     AgentRunResponse,
+    StdioCommandRequest,
     StdioErrorResponse,
@@
     while prompt := await asyncio.to_thread(input, '> '):
+        if prompt == '/undo':
+            arguments = {'conversation_id': str(conversation_id)}
+            print(await send(server, StdioCommandRequest(request_id='undo', command_id='undo', arguments=arguments)))
+            continue
         result = await run(server, AgentRunRequest(prompt=prompt, conversation_id=conversation_id))
```

The command changes nothing when you edited one of the files after these runs. It then returns these files as `conflicts`.
A snapshot cannot tell who changed a file during a run, so the undo also takes back your edits from that time.
Before each undo, the command keeps the present files as the snapshot `backup_id` of its result.

**You decide:**

- What the user can do with a conflict. [`plan_undo`](../native/snapshots.md#plan-an-undo) gives you the parts for another behavior, for example an undo of several turns.
- How the user takes an undo back. [`plan_redo`](../native/snapshots.md#take-an-undo-back) plans it from the result of the undo.
- What the model knows about the undo. Its messages still describe the changes, so tell it in the next prompt.

## 7. Run commands

`ShellCapability` adds the tool `shell`, which waits for the end of a command.
`ShellJobsCapability` adds tools for commands in the background, for example a development server:

```diff title="coding_agent/agent.py"
 from ovid_native.search import SearchCapability
+from ovid_native.shell.capability import ShellCapability
+from ovid_native.shell.jobs import ShellJobs
+from ovid_native.shell.jobs_capability import ShellJobsCapability
 from ovid_native.snapshots.hook import SnapshotHook
@@
     undo_hook: SnapshotHook[None],
+    jobs: ShellJobs,
 ) -> OvidAgent[None, str]:
@@
                 AskUserCapability(),
+                ShellCapability(),
+                ShellJobsCapability(jobs=jobs),
             ),
```

`ShellJobs` keeps the background commands of all conversations, so it lives as long as the server.
The end of the `async with` block stops these commands before the workspace closes:

```diff title="coding_agent/server.py"
-from ovid_core.server import AgentRegistration, allow_parent_process, create_stdio_server
+from ovid_core.server import AgentRegistration, ServerEventHub, allow_parent_process, create_stdio_server
@@
 from coding_agent.store import SqliteStore
+from ovid_native.shell.job_commands import build_shell_job_commands
+from ovid_native.shell.jobs import ShellJobs
 from ovid_native.snapshots.git import GitSnapshotStore
@@
-    async with NativeWorkspaceSession(root=root) as workspace:
+    events = ServerEventHub()
+    async with (
+        NativeWorkspaceSession(root=root) as workspace,
+        ShellJobs(workspace=workspace, publish=events.publish) as jobs,
+    ):
         agent = await build_agent(
@@
             undo_hook=undo_hook,
+            jobs=jobs,
         )
@@
-            commands=(build_undo_command(undo_hook, store),),
+            commands=(build_undo_command(undo_hook, store), *build_shell_job_commands(jobs)),
             authorize=allow_parent_process,
             store=store,
+            events=events,
+            report_sources=(jobs,),
         )
```

`report_sources` gives the conversation a report when a background command ends.
The report waits for your next prompt and goes to the model with it.
A client can also react to the event `shell_job.report_queued`, and start a run with `continue_pending` at once.

**You decide:**

- If your agent gets a shell at all. An approved command can do everything that your user account can do. [Shell tools and background commands](../native/shell.md#what-is-safe-and-what-is-not) names what the tools do and do not prevent.
- The environment and the limits of each command, with `ShellEnvironment` and `ShellLimits`.

## 8. Add a second agent

A second agent answers questions about the code, and only its answer goes to the main agent.
Thus the files that it reads do not fill the conversation.
Both agents share one definition, so the second agent cannot miss the workspace or the redactor:

```diff title="coding_agent/agent.py"
 import os
+from dataclasses import replace
 
@@
 from ovid_core.capabilities import AskUserCapability
+from ovid_core.child_runs import BackgroundChildRuns, ChildProfile, ChildRunCapability
 from ovid_core.read import ReadCapability
@@
-from ovid_native.files import WorkspaceFilesCapability
+from ovid_native.files import WorkspaceFileReadsCapability, WorkspaceFilesCapability
 from ovid_native.search import SearchCapability
@@
     jobs: ShellJobs,
+    background: BackgroundChildRuns,
 ) -> OvidAgent[None, str]:
+    shared = AgentDefinition[None, str](
+        model=ModelRef(name='main'),
+        deps_type=type(None),
+        output_type=str,
+        services=AgentServices((create_workspace_binding(workspace),)),
+        redactor=SecretRedactor.from_environment(os.environ),
+    )
+    explorer = await build_explorer(factory, shared)
+
     return await factory.build(
-        AgentDefinition[None, str](
-            model=ModelRef(name='main'),
-            deps_type=type(None),
-            output_type=str,
+        replace(
+            shared,
             instructions=('You are a coding agent. Run the tests of the project after a change.',),
@@
                 ShellJobsCapability(jobs=jobs),
+                ChildRunCapability(profiles=(explorer,), background=background),
             ),
             hooks=(undo_hook,),
-            services=AgentServices((create_workspace_binding(workspace),)),
-            redactor=SecretRedactor.from_environment(os.environ),
         )
     )
+
+
+async def build_explorer(factory: AgentFactory, shared: AgentDefinition[None, str]) -> ChildProfile[None]:
+    explorer = replace(
+        shared,
+        model=ModelRef(name='explorer'),
+        instructions=('Find the answer in the files of the project. You cannot change files.',),
+        capabilities=(ReadCapability(), SearchCapability(), WorkspaceFileReadsCapability()),
+    )
+    return ChildProfile(
+        name='explorer', description='Answers a question about the code.', agent=await factory.build(explorer)
+    )
```

`BackgroundChildRuns` lets the main agent continue while the second one works. It reports in the same way as a background command:

```diff title="coding_agent/server.py"
 from ovid_core.agents import AgentFactory
+from ovid_core.child_runs import BackgroundChildRuns
 from ovid_core.config import OvidConfig
@@
         ShellJobs(workspace=workspace, publish=events.publish) as jobs,
+        BackgroundChildRuns(history_store=store, events=events, shutdown_grace_seconds=5) as background,
     ):
@@
             jobs=jobs,
+            background=background,
         )
@@
-            report_sources=(jobs,),
+            report_sources=(background, jobs),
```

```diff title="coding_agent/__main__.py"
-    config = OvidConfig(models={'main': model})
+    config = OvidConfig(models={'main': model, 'explorer': model})
```

**You decide:**

- The model of the second agent. A cheaper one is often sufficient for a search.
- The tools of the second agent. This one cannot change a file, so it needs no approval.
- The limits. `ChildProfile` has `limits` and `timeout_seconds`, and `BackgroundChildRuns` limits the number of agents. [Child runs](../api/child_runs.md) describes them.

## 9. Shorten a long conversation

`CompactionCapability` replaces old messages with a summary before the conversation fills the context window of the model.
`collect_file_use` adds the list of the read and changed files, so the summary cannot lose them:

```diff title="coding_agent/agent.py"
 from ovid_core.child_runs import BackgroundChildRuns, ChildProfile, ChildRunCapability
+from ovid_core.compaction import CompactionCapability
 from ovid_core.read import ReadCapability
@@
 from ovid_native.files import WorkspaceFileReadsCapability, WorkspaceFilesCapability
+from ovid_native.files.file_use import collect_file_use
 from ovid_native.search import SearchCapability
@@
                 ChildRunCapability(profiles=(explorer,), background=background),
+                CompactionCapability(
+                    trigger_ratio=0.8,
+                    keep_tokens=20_000,
+                    summary_augmenters=(lambda messages: collect_file_use(messages).render(),),
+                ),
             ),
```

**You decide:**

- When a summary starts, with `trigger_ratio`, and how many recent tokens stay, with `keep_tokens`.
- The model and the prompt of the summary. [Compaction](../api/compaction.md) shows both.

## 10. Set permissions

Until now, each change and each command asks.
A `PermissionPolicy` replaces this with a mode, rules and restricted folders:

```diff title="coding_agent/agent.py"
 from dataclasses import replace
+from pathlib import Path
 
@@
 from ovid_core.compaction import CompactionCapability
+from ovid_core.permissions import ApprovalMode, PermissionPolicy, PermissionRule
 from ovid_core.read import ReadCapability
@@
     *,
+    root: Path,
     workspace: NativeWorkspaceSession,
@@
     background: BackgroundChildRuns,
+    mode: ApprovalMode,
 ) -> OvidAgent[None, str]:
@@
         output_type=str,
+        permissions=build_permissions(root, mode),
         services=AgentServices((create_workspace_binding(workspace),)),
@@
+def build_permissions(root: Path, mode: ApprovalMode) -> PermissionPolicy:
+    return PermissionPolicy(
+        workspace=root,
+        mode=mode,
+        rules=(
+            PermissionRule(tool='shell', match='git push*', verdict='deny'),
+            PermissionRule(tool='shell', match='git status*', verdict='allow'),
+            PermissionRule(path='docs/**', verdict='allow'),
+        ),
+        rule_names={'shell_start': 'shell'},
+        restricted_folders=('~/.ssh', '~/.aws'),
+    )
+
+
 async def build_explorer(factory: AgentFactory, shared: AgentDefinition[None, str]) -> ChildProfile[None]:
```

The policy is a part of the shared definition, so it also applies to the second agent.
`rule_names` gives `shell_start` the rules of `shell`. Without it, the rule against `git push` does not cover a background command.
The rule for `docs/**` covers the file tools. A command in that folder still asks, because it can also change files in other places.

```diff title="coding_agent/server.py"
 from ovid_core.config import OvidConfig
+from ovid_core.permissions import ApprovalMode
 from ovid_core.routing import ModelFactory
@@
     config: OvidConfig,
+    mode: ApprovalMode = 'ask',
     model_factory: ModelFactory | None = None,
@@
             AgentFactory(config=config, model_factory=model_factory),
+            root=root,
             workspace=workspace,
@@
             background=background,
+            mode=mode,
         )
```

```diff title="coding_agent/__main__.py"
     parser.add_argument('--state', type=Path, default=Path.home() / '.coding-agent', help='conversations and snapshots')
+    parser.add_argument('--approval', choices=('always_ask', 'ask', 'write', 'yolo'), default='ask')
     arguments = parser.parse_args()
@@
-        asyncio.run(serve(arguments.root, state=arguments.state, config=config))
+        asyncio.run(serve(arguments.root, state=arguments.state, config=config, mode=arguments.approval))
```

**You decide:**

- The default mode. In `write`, the agent changes the files of the project without a question. In `yolo`, it also runs commands.
- The rules and the restricted folders. They prevent accidents, and they are [not a security boundary](control-permissions.md#what-is-not-a-security-boundary).
- If you offer "always allow". [Keep the answers of the user](control-permissions.md#keep-the-answers-of-the-user) shows how to store such an answer.

## 11. Follow the rules of the project

Many projects tell an agent their rules in `AGENTS.md`.
This file loads them, and tells the model the Git branch, the changed files and the last commits at the start of each run:

```python title="coding_agent/project.py"
import logging
from pathlib import Path

from ovid_core.capabilities import InstructionSource, PerRunInstructions
from ovid_core.runtime import RunContext

from ovid_native.discovery.git import read_git_facts, render_git_facts
from ovid_native.discovery.instruction_files import (
    InstructionFilesRequest,
    load_instruction_files,
    render_instruction_files,
)
from ovid_native.discovery.models import DEVELOPMENT_DIRECTORY_EXCLUSIONS, NamedFileDiscoveryRequest


async def build_project_context(root: Path) -> tuple[InstructionSource[None], ...]:
    """Return the rules of the project, and a source that reads the state of its Git repository for each run."""
    nested = NamedFileDiscoveryRequest(filename='AGENTS.md', exclude_directories=DEVELOPMENT_DIRECTORY_EXCLUSIONS)
    found = await load_instruction_files(root, InstructionFilesRequest(folder_names=('CLAUDE.md',), nested=nested))
    for file in found.skipped:
        logging.warning(f'The agent does not know the rules in {file.path}: {file.reason}')

    async def describe_repository(_context: RunContext[None]) -> str:
        # Nobody asked the user about the project, so Git must start no program that the project configures.
        return render_git_facts(await read_git_facts(root, trusted=False))

    return (render_instruction_files(found), PerRunInstructions(describe_repository))
```

```diff title="coding_agent/agent.py"
+from coding_agent.project import build_project_context
 from ovid_native.files import WorkspaceFileReadsCapability, WorkspaceFilesCapability
@@
         output_type=str,
+        instructions=await build_project_context(root),
         permissions=build_permissions(root, mode),
@@
-            instructions=('You are a coding agent. Run the tests of the project after a change.',),
+            instructions=('You are a coding agent. Run the tests of the project after a change.', *shared.instructions),
@@
-        instructions=('Find the answer in the files of the project. You cannot change files.',),
+        instructions=('Find the answer in the files of the project. You cannot change files.', *shared.instructions),
```

**You decide:**

- The names of the rule files.
- If the project is trusted. The texts in these files go to the model, so a hostile project can give it instructions. [Git in a folder that nobody trusts](../native/project.md#git-in-a-folder-that-nobody-trusts) explains `trusted`.

## 12. Test the agent

`ScriptedModel` plays the model, so a test needs no provider and no key.
`open_stdio_client` runs the complete server in the process of the test:

```python title="test_coding_agent.py"
from functools import partial
from pathlib import Path

from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.testing import ScriptedModel, open_stdio_client
from ovid_core.tools import ToolCallApproved

from coding_agent.server import serve


async def test_a_new_file_waits_for_the_approval(tmp_path: Path) -> None:
    note = tmp_path / 'project' / 'note.txt'
    note.parent.mkdir()
    model = ScriptedModel(('write', {'path': 'note.txt', 'content': 'Hello.'}, 'write-1'), 'Done.')
    config = OvidConfig(models={name: ModelConfig(provider='test', model='scripted') for name in ('main', 'explorer')})
    start = partial(serve, note.parent, state=tmp_path / 'state', config=config, model_factory=model)

    async with open_stdio_client(start) as client:
        paused = await client.run('coding', 'Write a note.')
        assert not note.exists()

        answers = {'write-1': ToolCallApproved()}
        done = await client.run('coding', answers=answers, conversation_id=paused.conversation_id)

    assert (done.output, note.read_text()) == ('Done.', 'Hello.')
```

```bash
uv add --dev pytest pytest-asyncio
uv run python -m pytest -o asyncio_mode=auto
```

[Test an agent](test-an-agent.md) describes the scripted model, the client, and the test suite for your store.
The [tests of the example](https://github.com/EzyGang/ovid-native/blob/main/tests/test_example_agent.py) check each feature of this guide.

## What a product still needs

Your agent works, and these parts are missing for other users:

- **A user interface.** The client shows no progress, cannot stop a run, and shows the arguments of an approval as they are.
- **A sandbox.** The agent runs with all rights of your user account. The approvals and the rules do not stop a person or a model that wants to avoid them. Use a container, a virtual machine or another user account.
- **Trust.** The agent opens each project without a question. Ask the user before you load the rules of a project that is new.
- **Sign-in.** The key comes from the environment. [Serve a local application](serve-a-local-application.md) adds a sign-in for a provider account.
- **Settings.** The models, the rules and the folders are in the code. [Rebuild an agent after a change](embed-agents.md#rebuild-an-agent-after-a-change) applies new settings while the server runs.
- **More tools.** Add [your own tools](extend-an-agent.md), Agent Skills, MCP servers, or [plugins](../api/plugins.md).
