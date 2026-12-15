import json
from hashlib import sha256
from typing import Any

import boto3
import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pytest_mock import MockerFixture

from ovid_core import AgentDefinition
from ovid_core.capabilities import (
    AnthropicPromptCacheCapability,
    CapabilityModelSettings,
    OpenAIPromptCacheKeyCapability,
)
from ovid_core.capabilities.prompt_cache import PromptCacheRoute
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId
from tests.support.agent_consumer import AddTool, AgentDependencies, ConsumerToolset
from tests.support.agent_helpers import create_agent_factory


ANTHROPIC_EVENTS = (
    {
        'type': 'message_start',
        'message': {
            'id': 'msg_1',
            'type': 'message',
            'role': 'assistant',
            'model': 'claude-sonnet-4-6',
            'content': [],
            'usage': {'input_tokens': 10, 'output_tokens': 0},
        },
    },
    {'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
    {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'done'}},
    {'type': 'content_block_stop', 'index': 0},
    {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 2}},
    {'type': 'message_stop'},
)
OPENROUTER_REPLY = {
    'id': 'gen-1',
    'object': 'chat.completion',
    'created': 1,
    'model': 'anthropic/claude-sonnet-4.5',
    'provider': 'Anthropic',
    'choices': [
        {'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'done'}},
    ],
    'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12},
}
BEDROCK_EVENTS = (
    {'messageStart': {'role': 'assistant'}},
    {'contentBlockDelta': {'contentBlockIndex': 0, 'delta': {'text': 'done'}}},
    {'contentBlockStop': {'contentBlockIndex': 0}},
    {'messageStop': {'stopReason': 'end_turn'}},
    {'metadata': {'usage': {'inputTokens': 10, 'outputTokens': 2, 'totalTokens': 12}}},
)
ONE_HOUR = {'type': 'ephemeral', 'ttl': '1h'}


class SearchTool(AddTool):
    id = 'search'
    defer_loading = True


@pytest.mark.parametrize('route', ['anthropic', 'bedrock', 'openrouter'])
def test_prompt_cache_contributes_explicit_route_settings(route: PromptCacheRoute) -> None:
    capability = AnthropicPromptCacheCapability[None](route=route, ttl='1h')

    assert capability.id == 'anthropic-prompt-cache'
    assert capability.contributions.model_settings == CapabilityModelSettings(
        values={
            f'{route}_cache_tool_definitions': '1h',
            f'{route}_cache_instructions': '1h',
            f'{route}_cache_messages': '1h',
        },
    )
    assert AnthropicPromptCacheCapability[None](route=route).contributions.model_settings.values == {
        f'{route}_cache_tool_definitions': '5m',
        f'{route}_cache_instructions': '5m',
        f'{route}_cache_messages': '5m',
    }


async def run_once(model: Model, route: PromptCacheRoute, *tools: AddTool) -> None:
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        instructions=('Answer briefly.',),
        toolsets=(ConsumerToolset(tools),),
        capabilities=(AnthropicPromptCacheCapability[AgentDependencies](route=route, ttl='1h'),),
    )
    agent = await create_agent_factory({'primary': model}).build(definition)

    result = await agent.run('Add numbers.', deps=AgentDependencies(prefix='cache'))

    assert result.output == 'done'


def create_recording_client(reply: httpx2.Response, bodies: list[dict[str, Any]]) -> httpx2.AsyncClient:
    def respond(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return reply

    return httpx2.AsyncClient(transport=httpx2.MockTransport(respond))


async def test_anthropic_request_marks_last_tool_system_prompt_and_latest_turn() -> None:
    bodies: list[dict[str, Any]] = []
    events = ''.join(f'event: {event["type"]}\ndata: {json.dumps(event)}\n\n' for event in ANTHROPIC_EVENTS)
    reply = httpx2.Response(200, text=events, headers={'content-type': 'text/event-stream'})
    client = AsyncAnthropic(api_key='test', http_client=create_recording_client(reply, bodies))
    model = AnthropicModel('claude-sonnet-4-6', provider=AnthropicProvider(anthropic_client=client))

    await run_once(model, 'anthropic', AddTool(), SearchTool())

    [body] = bodies
    assert 'cache_control' not in body
    assert body['messages'][-1]['content'][-1]['cache_control'] == ONE_HOUR
    assert body['system'][-1]['cache_control'] == ONE_HOUR
    tools = {tool['name']: tool for tool in body['tools']}
    assert tools['add']['cache_control'] == ONE_HOUR
    assert 'cache_control' not in tools['search']
    assert tools['search']['defer_loading'] is True


async def test_openrouter_request_marks_last_tool_system_prompt_and_last_message() -> None:
    bodies: list[dict[str, Any]] = []
    reply = httpx2.Response(200, json=OPENROUTER_REPLY)
    provider = OpenRouterProvider(api_key='test', http_client=create_recording_client(reply, bodies))
    model = OpenRouterModel('anthropic/claude-sonnet-4.5', provider=provider)

    await run_once(model, 'openrouter', AddTool())

    [body] = bodies
    system, user = body['messages']
    assert system['content'][-1]['cache_control'] == ONE_HOUR
    assert user['content'][-1]['cache_control'] == ONE_HOUR
    assert body['tools'][-1]['cache_control'] == ONE_HOUR


async def test_bedrock_request_puts_cache_points_after_tools_system_prompt_and_last_message(
    mocker: MockerFixture,
) -> None:
    client = boto3.client(
        'bedrock-runtime',
        region_name='us-east-1',
        aws_access_key_id='test',
        aws_secret_access_key='test',
    )
    stream = mocker.MagicMock()
    stream.__iter__.return_value = iter(BEDROCK_EVENTS)
    converse = mocker.patch.object(client, 'converse_stream', return_value={'stream': stream})
    model = BedrockConverseModel(
        'us.anthropic.claude-sonnet-4-5-20250929-v1:0',
        provider=BedrockProvider(bedrock_client=client),
    )

    await run_once(model, 'bedrock', AddTool())

    request = converse.call_args.kwargs
    cache_point = {'cachePoint': {'type': 'default', 'ttl': '1h'}}
    assert request['toolConfig']['tools'][-1] == cache_point
    assert request['system'][-1] == cache_point
    assert request['messages'][-1]['content'][-1] == cache_point


async def test_openai_requests_carry_one_hashed_cache_key_for_each_conversation() -> None:
    bodies: list[dict[str, Any]] = []
    message = {
        'type': 'message',
        'id': 'msg_1',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': 'done', 'annotations': []}],
    }
    reply = httpx2.Response(
        200,
        json={
            'id': 'resp_1',
            'object': 'response',
            'created_at': 1,
            'model': 'gpt-5.6',
            'status': 'completed',
            'output': [message],
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
        },
    )
    client = AsyncOpenAI(api_key='test', http_client=create_recording_client(reply, bodies))
    model = OpenAIResponsesModel('gpt-5.6', provider=OpenAIProvider(openai_client=client))
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(OpenAIPromptCacheKeyCapability[AgentDependencies](),),
    )
    agent = await create_agent_factory({'primary': model}).build(definition)
    first, second = ConversationId.new(), ConversationId.new()

    for conversation_id in (first, first, second):
        await agent.run('Hi.', deps=AgentDependencies(prefix='key'), conversation_id=conversation_id)

    keys = [sha256(str(conversation_id).encode()).hexdigest() for conversation_id in (first, first, second)]
    assert [body['prompt_cache_key'] for body in bodies] == keys
    assert keys[0] != keys[2]
