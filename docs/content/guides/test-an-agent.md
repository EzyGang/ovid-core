# Test an agent

`ovid_core.testing` contains the parts to test an agent without a provider, a network, or an account:

- `ScriptedModel` answers each model request with the next step of your script.
- The store suites contain a test for each rule of a store contract.

The package is a part of `ovid-core` and does not import a test runner.
The examples use pytest with [`pytest-asyncio`](https://pytest-asyncio.readthedocs.io) in the `auto` mode.

## Test a run with a scripted model

This test runs an agent with one tool. The model first calls the tool, and then answers:

```python title="test_weather_agent.py"
from ovid_core import AgentDefinition, AgentFactory, BaseModel
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.messages import ToolReturnPart
from ovid_core.routing import ModelRef
from ovid_core.runtime import RunResult
from ovid_core.testing import ScriptedModel
from ovid_core.tools import BaseTool, ToolExecutionContext, ToolResult


class WeatherArgs(BaseModel):
    city: str


class WeatherTool(BaseTool[None, WeatherArgs, ToolResult]):
    id = 'get_weather'
    description = 'Get the weather of a city.'
    args_type = WeatherArgs
    result_type = ToolResult

    async def execute(self, context: ToolExecutionContext[None], arguments: WeatherArgs) -> ToolResult:
        return ToolResult(content=f'{arguments.city}: rain')


WEATHER_AGENT = AgentDefinition[None, str](
    model=ModelRef(name='default'),
    deps_type=type(None),
    output_type=str,
    instructions=('Answer in one sentence.',),
    capabilities=(BaseCapability(id='weather', contributions=CapabilityContributions(tools=(WeatherTool(),))),),
)


async def test_the_agent_answers_with_the_weather_of_the_tool() -> None:
    model = ScriptedModel(('get_weather', {'city': 'Oslo'}), 'It rains in Oslo.')
    config = OvidConfig(models={'default': ModelConfig(provider='test', model='scripted')})
    agent = await AgentFactory(config=config, model_factory=model).build(WEATHER_AGENT)

    result = await agent.run('How is the weather in Oslo?', deps=None)

    assert isinstance(result, RunResult)
    assert result.output == 'It rains in Oslo.'
    [returned] = model.requests[1][-1].parts
    assert isinstance(returned, ToolReturnPart)
    assert returned.content == 'Oslo: rain'
    assert model.visible_tools[0] == {'get_weather'}
```

`ScriptedModel` is a `ModelFactory`, so your application uses the same agent definition in the test and in production.
One instance answers for each model of the configuration.

### Steps

| Step | Response of the model |
| --- | --- |
| `'Done.'` | A text |
| `('read', {'path': 'a.py'})` | A tool call. It gets the ID `call-1`, `call-2`, and so on, in the order of all tool calls of the model. |
| `('read', {'path': 'a.py'}, 'read-1')` | A tool call with your ID |
| `['I read it.', ('read', {'path': 'a.py'})]` | One response with several parts |
| `lambda messages: ...` | The step that the function returns for the messages of the request |

- For a structured output, call the output tool: `('final_result', {'version': '1.2'})`.
- Give an ID to each tool call when a second model continues the same conversation. The default IDs start again with each instance.
- An async function can wait before it returns the step. Use it to steer or to cancel a run while the model answers.
- A request without a step stops the run with `AgentRunError`, and the message names the number of the request.
- `ScriptedModel(..., context_window=8_000)` sets the context window. The model reports an estimate of the input tokens, so a compaction with `trigger_ratio` starts as with a provider.

### Records

Each of these lists has one item for each model request:

| Attribute | Content |
| --- | --- |
| `requests` | The messages as a tuple of `AgentMessage` |
| `visible_tools` | The names of the function tools |
| `instructions` | The text of the instructions, or `None` |

## Test an approval

A tool that needs an approval ends the run with `DeferredRunResult`.
Continue the run with the answers of the user:

```python title="test_weather_agent.py"
from dataclasses import replace

from ovid_core.runtime import DeferredRunResult
from ovid_core.tools import ToolApproval, ToolCallDenied


async def test_a_denied_call_does_not_run() -> None:
    model = ScriptedModel(('get_weather', {'city': 'Oslo'}, 'weather-1'), 'I cannot get the weather.')
    config = OvidConfig(models={'default': ModelConfig(provider='test', model='scripted')})
    definition = replace(WEATHER_AGENT, tool_approval=ToolApproval(required=True))
    agent = await AgentFactory(config=config, model_factory=model).build(definition)

    paused = await agent.run('How is the weather in Oslo?', deps=None)
    assert isinstance(paused, DeferredRunResult)
    resume = paused.requests.resume({'weather-1': ToolCallDenied(message='No network.')})
    result = await agent.run(None, resume=resume, deps=None, messages=paused.history or paused.messages)

    assert isinstance(result, RunResult)
    assert result.output == 'I cannot get the weather.'
    [returned] = model.requests[1][-1].parts
    assert isinstance(returned, ToolReturnPart)
    assert (returned.outcome, returned.content) == ('denied', 'No network.')
```

## Test a server without a client

`create_agent_app` returns an ASGI application. `httpx2` calls it in the process of the test, without a port.
`ovid-core` installs `httpx2`, and the server needs the extra `ovid-core[server]`:

```python title="test_weather_agent.py"
import httpx2

from ovid_core import InMemoryConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRegistration, AgentRunRequest, AuthorizationResult, RequestContext, create_agent_app


async def authorize(context: RequestContext, agent_id: str) -> AuthorizationResult:
    return AuthorizationResult(allowed=context.get_header('authorization') == 'Bearer secret', principal='user-1')


async def build_dependencies(context: RequestContext, authorization: AuthorizationResult) -> None:
    return None


async def test_the_server_stores_the_run_of_an_authorized_user() -> None:
    config = OvidConfig(models={'default': ModelConfig(provider='test', model='scripted')})
    agent = await AgentFactory(config=config, model_factory=ScriptedModel('It rains.')).build(WEATHER_AGENT)
    registration = AgentRegistration(
        id='weather', description='Answer weather questions.', agent=agent, dependencies=build_dependencies
    )
    store = InMemoryConversationStore()
    app = create_agent_app(agents=(registration,), authorize=authorize, store=store)
    conversation_id = ConversationId.new()
    body = AgentRunRequest(prompt='How is the weather?', conversation_id=conversation_id).model_dump(mode='json')

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url='http://test') as client:
        refused = await client.post('/agents/weather/events', json=body)
        answered = await client.post('/agents/weather/events', json=body, headers={'Authorization': 'Bearer secret'})

    assert '"code":"forbidden"' in refused.text
    assert '"output":"It rains."' in answered.text
    assert len(await store.load(conversation_id)) == 2
```

HTTP, AG-UI and stdio servers use the same runtime for authorization, storage, limits and events.

## Check a store

Each suite is a base class. Subclass it in your tests, and return your store from `open_store`:

| Suite | Contract |
| --- | --- |
| `ConversationStoreSuite` | `ConversationStore`, and each of `ConversationHistoryStore`, `DeferredToolRequestStore`, `ConversationJournalStore` and `ConversationTreeStore` that the store implements |
| `ConversationStateStoreSuite` | `ConversationStateStore` |
| `TokenStoreSuite` | `TokenStore`. Implement `build_tokens(label)` too. |
| `ArtifactStoreSuite` | `ArtifactStore` |
| `PrunedResultStoreSuite` | `PrunedResultStore` |

```python title="test_state_store.py"
from ovid_core.conversation_state import InMemoryConversationStateStore
from ovid_core.testing import ConversationStateStoreSuite


class TestStateStore(ConversationStateStoreSuite):
    durable = False

    async def open_store(self) -> InMemoryConversationStateStore:
        return InMemoryConversationStateStore()
```

[Durable implementation pattern](../api/persistence.md#durable-implementation-pattern) shows a complete SQLite store with its suite.

These rules apply to each suite:

- A runner makes one instance of the class for each case. Each case starts without data.
- A case can call `open_store` again to simulate a restart. Each call in one case must open the same data.
- `close_store` releases what `open_store` took. The default does nothing.
- `durable = False` skips the restart cases. Use it only for a store that keeps its data in memory.
- `crash_store` of `ConversationStoreSuite` drops a store without a clean close. The suite skips the crash case until you override it.
- A failed case names the broken rule, the expected value, and the actual value.
- A skipped case names the protocol or the setting that is missing, and the feature that the store does not support without it.

The suites do not simulate a failure in the middle of a write, for example a full disk. Add these tests for your storage.

### Use another test runner

The cases are async methods without arguments, and they raise `AssertionError` or `unittest.SkipTest`.
With `unittest`, add `IsolatedAsyncioTestCase` as a second base class:

```python title="test_state_store_unittest.py"
from unittest import IsolatedAsyncioTestCase

from ovid_core.conversation_state import InMemoryConversationStateStore
from ovid_core.testing import ConversationStateStoreSuite


class StateStoreTest(ConversationStateStoreSuite, IsolatedAsyncioTestCase):
    durable = False

    async def open_store(self) -> InMemoryConversationStateStore:
        return InMemoryConversationStateStore()
```
