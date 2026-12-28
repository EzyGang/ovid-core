import json
from collections.abc import AsyncIterator
from typing import cast

from ag_ui.core.types import RunAgentInput
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from starlette.applications import Starlette

from ovid_core import InMemoryConversationStore
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRegistration, create_ag_ui_app, create_agent_app
from tests.server.server_helpers import allow, build_registration, open_server_client
from tests.support.agent_consumer import AgentDependencies


_SECRET = 'sk-live-0123456789'
_HEADERS = {'Authorization': 'Bearer allowed'}


async def _call_then_tell(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
    """Call an unknown tool with the key, then write the key in two pieces."""
    del info
    last = messages[-1]
    if isinstance(last, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in last.parts):
        for text in ('The key is ', 'sk-live-01', '23456789.', ' End sk-'):
            yield text
        return

    yield {0: DeltaToolCall(name='send', json_args=json.dumps({'text': _SECRET}), tool_call_id='call-1')}


async def _build_registration() -> AgentRegistration[AgentDependencies, str]:
    return await build_registration(
        model=FunctionModel(stream_function=_call_then_tell), redactor=SecretRedactor((('key', _SECRET),))
    )


async def test_a_run_response_and_a_tree_preview_show_no_secret_and_the_store_keeps_the_messages() -> None:
    store, conversation_id = InMemoryConversationStore(), ConversationId.new()
    app = create_agent_app(agents=(await _build_registration(),), authorize=allow, store=store)

    async with open_server_client(app) as client:
        body = {'prompt': f'Use {_SECRET}.', 'conversation_id': str(conversation_id)}
        streamed = await client.post('/agents/writer/events', headers=_HEADERS, json=body)
        tree = await client.get(f'/agents/writer/conversations/{conversation_id}/tree', headers=_HEADERS)

    stored = str(await store.load(conversation_id))
    assert 'The key is [secret: key]. End sk-' in streamed.text
    assert 'sk-live' not in streamed.text
    assert [entry['preview'] for entry in tree.json()['entries']][::3] == [
        'Use [secret: key].',
        'The key is [secret: key]. End sk-',
    ]
    assert f'Use {_SECRET}.' in stored
    assert f'The key is {_SECRET}. End sk-' in stored


async def test_the_ag_ui_events_show_no_secret() -> None:
    app = cast(Starlette, create_ag_ui_app(agents=(await _build_registration(),), authorize=allow))
    request = RunAgentInput.model_validate(
        {
            'threadId': 'thread-1',
            'runId': 'client-run',
            'state': {},
            'messages': [{'id': 'user', 'role': 'user', 'content': 'Write.'}],
            'tools': [],
            'context': [],
            'forwardedProps': {},
        }
    )

    async with open_server_client(app) as client:
        response = await client.post(
            '/agents/writer', headers=_HEADERS, json=request.model_dump(mode='json', by_alias=True)
        )

    events = [json.loads(line.removeprefix('data: ')) for line in response.text.splitlines() if line]
    texts = [event['delta'] for event in events if event['type'] == 'TEXT_MESSAGE_CONTENT']
    arguments = [event['delta'] for event in events if event['type'] == 'TOOL_CALL_ARGS']
    assert 'sk-live' not in response.text
    assert ''.join(texts) == 'The key is [secret: key]. End sk-'
    assert ''.join(arguments) == '{"text": "[secret: key]"}'
