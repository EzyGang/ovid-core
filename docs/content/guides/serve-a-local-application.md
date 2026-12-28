# Serve a local application

A desktop application, an editor extension or a terminal can start an agent as a child process.
It then sends requests to the stdin of the server, and reads the responses from the stdout.
This guide builds such a server with three ready-made command sets:

| Command set | What the application can do |
| --- | --- |
| `build_authentication_commands` | Sign the user in to a model provider and out of it |
| `build_task_commands` | List, cancel and answer the background tasks of a conversation |
| `build_mcp_commands` | Show and test the MCP servers, and sign the user in to them |

You register each command set. The server adds none of them for you.
Command sets exist only for the stdio server. An HTTP application adds its own routes and calls the same services.

## Build the server

The example keeps everything in memory, so it needs no provider and no account:

```python title="local_server.py"
from collections.abc import Sequence
from importlib.metadata import version

from ovid_core import AgentDefinition, AgentFactory, BaseModel, InMemoryConversationStore
from ovid_core.authentication import (
    AuthenticationService,
    CredentialStore,
    ProviderRegistry,
    StoredAPIKeyBinding,
    create_api_key_provider_definition,
)
from ovid_core.child_runs import BackgroundChildRuns, ChildProfile, ChildRunCapability
from ovid_core.config import OvidConfig
from ovid_core.credentials import EnvironmentCredentialResolver
from ovid_core.mcp import MCPOAuthRecord, MCPServerConfig
from ovid_core.oauth import MemoryTokenStore
from ovid_core.policy import AgentUsageLimits
from ovid_core.redaction import SecretRedactor
from ovid_core.routing import ModelFactory, ModelProviderOption, ModelRef, SelectionOption
from ovid_core.server import (
    AgentRegistration,
    ServerEventHub,
    allow_parent_process,
    build_authentication_commands,
    build_mcp_commands,
    build_task_commands,
    create_stdio_server,
    register_command,
    wrap_contextless_command,
)
from pydantic import SecretStr


class VersionResult(BaseModel):
    version: str


async def get_version() -> VersionResult:
    return VersionResult(version=version('ovid-core'))


async def serve(config: OvidConfig, model_factory: ModelFactory, api_keys: CredentialStore[SecretStr]) -> None:
    store, events, redactor = InMemoryConversationStore(), ServerEventHub(), SecretRedactor()
    background = BackgroundChildRuns(
        history_store=store, store_for=lambda _: store, events=events, shutdown_grace_seconds=3
    )
    factory = AgentFactory(config=config, model_factory=model_factory)
    researcher = await factory.build(
        AgentDefinition(model=ModelRef(name='researcher'), deps_type=type(None), output_type=str, redactor=redactor)
    )
    profile = ChildProfile(name='researcher', description='Finds facts.', agent=researcher, limits=AgentUsageLimits())
    tasks = ChildRunCapability(profiles=(profile,), store_for=lambda _: store, background=background)
    writer = await factory.build(
        AgentDefinition(
            model=ModelRef(name='writer'),
            deps_type=type(None),
            output_type=str,
            capabilities=(tasks,),
            redactor=redactor,
        )
    )

    openai = create_api_key_provider_definition(
        options=ModelProviderOption(
            value='openai', label='OpenAI', models=(SelectionOption(value='gpt-6.1-sol', label='GPT-6.1 Sol'),)
        ),
        binding=StoredAPIKeyBinding(api_keys),
    )
    mcp_tokens: dict[str, MemoryTokenStore[MCPOAuthRecord]] = {}

    async def load_mcp_servers() -> Sequence[MCPServerConfig]:
        return config.mcp_servers

    server = create_stdio_server(
        agents=(AgentRegistration(id='writer', description='Writes texts.', agent=writer),),
        commands=(
            *build_authentication_commands(AuthenticationService(ProviderRegistry((openai,)))),
            *build_task_commands(background, redactor),
            *build_mcp_commands(
                load_servers=load_mcp_servers,
                token_stores=lambda mcp_server: mcp_tokens.setdefault(mcp_server.id, MemoryTokenStore()),
                credential_resolver=EnvironmentCredentialResolver(),
                describe_sign_in=lambda server_id: f'Open the settings and connect {server_id}.',
            ),
            register_command(
                command_id='version',
                description='The version of the server',
                handler=wrap_contextless_command(get_version),
            ),
        ),
        authorize=allow_parent_process,
        store=store,
        events=events,
        report_sources=(background,),
    )
    try:
        await server.run()
    finally:
        await background.aclose()
```

Replace these parts in your application:

- `InMemoryConversationStore` and `MemoryTokenStore` lose their data at the end of the process. Use [durable stores](../api/persistence.md#durable-implementation-pattern).
- `api_keys` is your store for the API key. A [`TokenCodec`](../api/credentials.md#store-sign-in-tokens) converts OAuth tokens to text and back.
- `load_mcp_servers` runs again for each command, so read your settings file there.
- `create_default_provider_registry` gives you all providers that Pydantic AI supports.

`writer` has no dependencies, so its registration has no `dependencies` callback.

## Know what the authorization checks

`allow_parent_process` allows each request that arrives on stdin.
The operating system already decided who can start the server and who can write to its stdin.
The callback refuses each HTTP request, so an HTTP server with this callback does not become open to everybody.

**Warning:** Do not use `allow_parent_process` when the parent process forwards requests of other users.
Each of them then has all rights of the user account that runs the server.

An `AuthorizationCallback` of your own gets the request context and the resource ID, for example `command:task-cancel`.
It does not get the arguments of the command, so it cannot decide about one conversation or one provider.
The task commands refuse a task of another conversation, but the client selects the conversation ID.
The command sets are thus made for one local user, and not for a server with several users.

## Write your own command

`register_command` returns a `CommandRegistration` whose result is a Pydantic model.
Select the helper for the handler from what the command needs:

| Your function needs | Helper |
| --- | --- |
| Nothing | `wrap_contextless_command(function)` |
| The arguments | `build_command_handler(ArgumentsModel, function)` |
| The arguments, the request context and the principal | `@validate_command_arguments(ArgumentsModel)` |

[Command helpers](../api/server.md#command-helpers) describes the limits and the errors.

## Test the server

`open_stdio_client` runs the server in the process of the test.
This test signs in, starts a background task, and reads its result after the run of the parent agent:

```python title="test_local_server.py"
import asyncio

from local_server import serve
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import AgentMessage
from ovid_core.testing import ScriptedModel, open_stdio_client
from pydantic import SecretStr


class MemoryKeyStore:
    key: SecretStr | None = None

    async def load(self) -> SecretStr | None:
        return self.key

    async def save(self, credential: SecretStr, /) -> None:
        self.key = credential

    async def delete(self) -> None:
        self.key = None


async def test_the_client_signs_in_and_reads_a_background_task() -> None:
    parent_ended = asyncio.Event()

    async def answer(messages: tuple[AgentMessage, ...]) -> str:
        await parent_ended.wait()
        return 'Oslo.'

    task = ('task', {'profile': 'researcher', 'prompt': 'Find the capital.', 'background': True})
    model = ScriptedModel(task, 'The researcher works.', models={'researcher': ScriptedModel(answer)})
    names = ('writer', 'researcher')
    config = OvidConfig(models={name: ModelConfig(provider='test', model='scripted') for name in names})
    api_keys = MemoryKeyStore()

    async with open_stdio_client(lambda: serve(config, model, api_keys)) as client:
        started = await client.run_command('auth-start', {'provider': 'openai', 'flow': 'api-key'})
        await client.run_command('auth-submit', {'session_id': started['session_id'], 'value': 'my-key'})

        result = await client.run('writer', 'What is the capital?')
        parent_ended.set()
        await client.wait_for_event('child_run.finished')
        listed = await client.run_command('tasks-list', {'conversation_id': str(result.conversation_id)})
        servers = await client.run_command('mcp-list')

    assert api_keys.key == SecretStr('my-key')
    assert result.output == 'The researcher works.'
    assert [(item['state'], item['output']) for item in listed['tasks']] == [('completed', 'Oslo.')]
    assert servers == {'servers': []}
```

[Test a stdio server](test-an-agent.md#test-a-stdio-server) describes the client.
