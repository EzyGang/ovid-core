import asyncio
from collections.abc import AsyncIterator, Callable
from uuid import NAMESPACE_URL, uuid5

import pytest
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCalls

from ovid_core import InMemoryConversationStore
from ovid_core.persistence import ConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRunRequest, ServerConfig, create_ag_ui_app, create_agent_app
from tests.server.server_helpers import ALLOWED, allow, build_ag_ui_body, open_server_client, post_run
from tests.support.deferred_consumer import SafeTool
from tests.support.partial_consumer import (
    AppendOnlyStore,
    WaitingTool,
    build_registration,
    build_tool_call,
    count_returned_calls,
    get_shape,
)


_AG_UI_CONVERSATION_ID = ConversationId(root=uuid5(NAMESPACE_URL, 'ovid-ag-ui:writer:thread-1'))


@pytest.mark.parametrize('store_type', [InMemoryConversationStore, AppendOnlyStore])
async def test_ag_ui_persists_partial_transcript(store_type: Callable[[], ConversationStore]) -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        del info
        if count_returned_calls(messages):
            raise ModelAPIError('partial', 'provider down')
        yield build_tool_call('safe', 'c1')

    store = store_type()
    app = create_ag_ui_app(agents=(await build_registration(stream, (SafeTool(),)),), authorize=allow, store=store)
    async with open_server_client(app) as client:
        response = await client.post('/agents/writer', headers=ALLOWED, json=build_ag_ui_body())

    assert '"type":"RUN_ERROR"' in response.text
    assert get_shape(await store.load(_AG_UI_CONVERSATION_ID)) == [
        ('request', 'complete', ('user_prompt:Write.',)),
        ('response', 'complete', ('call:c1',)),
        ('request', 'complete', ('return:c1:success',)),
        ('response', 'interrupted', ('text:[Run ended: failed: Provider request failed (unavailable)]',)),
    ]


async def test_ag_ui_cancellation_during_tool_persists_partial_transcript() -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[DeltaToolCalls]:
        del messages, info
        yield build_tool_call('wait', 'c1')

    tool = WaitingTool()
    store = InMemoryConversationStore()
    app = create_ag_ui_app(agents=(await build_registration(stream, (tool,)),), authorize=allow, store=store)

    async with open_server_client(app) as client:
        request = asyncio.create_task(client.post('/agents/writer', headers=ALLOWED, json=build_ag_ui_body()))
        await tool.started.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request

    assert get_shape(await store.load(_AG_UI_CONVERSATION_ID)) == [
        ('request', 'complete', ('user_prompt:Write.',)),
        ('response', 'complete', ('call:c1',)),
        ('request', 'interrupted', ()),
        ('response', 'interrupted', ('text:[Run ended: cancelled: Run cancelled]',)),
    ]


@pytest.mark.parametrize('transport', ['http', 'ag-ui'])
@pytest.mark.parametrize(
    ('config', 'completes'),
    [(ServerConfig(request_timeout_seconds=0.1), True), (ServerConfig(run_timeout_seconds=0.1), False)],
)
async def test_only_the_run_timeout_ends_a_run(transport: str, config: ServerConfig, completes: bool) -> None:
    async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        del messages, info
        await asyncio.sleep(0.3)
        yield 'done'

    agents = (await build_registration(stream),)
    if transport == 'http':
        async with open_server_client(create_agent_app(agents=agents, authorize=allow, config=config)) as client:
            last = (await post_run(client, AgentRunRequest(prompt='Wait.')))[-1]
        assert last['kind'] == ('run_result' if completes else 'server_error')
        return

    async with open_server_client(create_ag_ui_app(agents=agents, authorize=allow, config=config)) as client:
        response = await client.post('/agents/writer', headers=ALLOWED, json=build_ag_ui_body())
    assert ('"type":"RUN_FINISHED"' in response.text) is completes
    assert ('"type":"RUN_ERROR"' in response.text) is not completes
