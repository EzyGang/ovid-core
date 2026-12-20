import json
from collections.abc import AsyncIterable
from typing import Any, cast

import httpx2
from pydantic_ai import Agent, AgentStreamEvent, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ThinkingPart, ToolCallPart
from pydantic_ai.models import Model

from ovid_core.config import ModelConfig
from tests.support.claude_api import (
    build_blocks_stream_response,
    build_message_response,
    build_text_block,
    build_tool_block,
    open_claude_factory,
)


_CONFIG = ModelConfig(provider='claude-subscription', model='claude-sonnet-5', settings={'max_tokens': 1024})
_FALLBACK = {
    'type': 'fallback',
    'from': {'model': 'claude-sonnet-5'},
    'to': {'model': 'claude-opus-4-8'},
    'trigger': {'type': 'refusal'},
}
_FALLBACK_DETAILS = {key: value for key, value in _FALLBACK.items() if key != 'type'}


def _build_thinking_block(thinking: str) -> dict[str, Any]:
    return {'type': 'thinking', 'thinking': thinking, 'signature': f'signature-{thinking}'}


async def _run_agent(
    responses: list[httpx2.Response], *, stream: bool
) -> tuple[list[ModelMessage], list[str], list[httpx2.Request]]:
    requests: list[httpx2.Request] = []
    read_paths: list[str] = []

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return responses.pop(0)

    async def ignore_events(_ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _event in events:
            pass

    async with open_claude_factory(handle_backend_request) as (factory, _store):
        handle = await factory.build(model_id='claude', config=_CONFIG)
        agent = Agent(cast(Model, handle.runtime))

        @agent.tool_plain
        def read(path: str) -> str:
            read_paths.append(path)
            return 'file text'

        async with cast(Model, handle.runtime):
            result = await agent.run('Read the file.', event_stream_handler=ignore_events if stream else None)

    return result.all_messages(), read_paths, requests


async def test_streamed_fallback_keeps_only_the_parts_after_the_boundary() -> None:
    responses = [
        build_blocks_stream_response(
            _build_thinking_block('first'),
            _FALLBACK,
            _build_thinking_block('second'),
            build_text_block('Reading.'),
            build_tool_block('read', {'path': 'a.md'}),
            stop_reason='tool_use',
        ),
        build_blocks_stream_response(build_text_block('done')),
    ]

    messages, read_paths, requests = await _run_agent(responses, stream=True)

    response = messages[1]
    assert isinstance(response, ModelResponse)
    assert [type(part) for part in response.parts] == [ThinkingPart, TextPart, ToolCallPart]
    assert cast(ThinkingPart, response.parts[0]).content == 'second'
    assert response.model_name == 'claude-opus-4-8'
    assert response.provider_details is not None
    assert response.provider_details['fallback'] == _FALLBACK_DETAILS
    assert read_paths == ['a.md']
    replayed = json.loads(requests[1].content)['messages'][1]['content']
    assert [block['type'] for block in replayed] == ['thinking', 'text', 'tool_use']
    assert replayed[0]['thinking'] == 'second'


async def test_streamed_tool_call_before_the_fallback_does_not_run() -> None:
    responses = [
        build_blocks_stream_response(
            build_tool_block('read', {'path': 'a.md'}), _FALLBACK, build_text_block('answer'), stop_reason='end_turn'
        ),
    ]

    messages, read_paths, _requests = await _run_agent(responses, stream=True)

    assert read_paths == []
    assert [type(part) for part in messages[1].parts] == [TextPart]


async def test_non_streamed_fallback_response_maps_without_the_fallback_block() -> None:
    responses = [build_message_response(_FALLBACK, build_text_block('answer'))]

    messages, _read_paths, _requests = await _run_agent(responses, stream=False)

    response = messages[1]
    assert isinstance(response, ModelResponse)
    assert [type(part) for part in response.parts] == [TextPart]
    assert response.model_name == 'claude-opus-4-8'
    assert response.provider_details is not None
    assert response.provider_details['fallback'] == _FALLBACK_DETAILS


async def test_streamed_response_without_a_fallback_keeps_all_parts() -> None:
    responses = [build_blocks_stream_response(_build_thinking_block('only'), build_text_block('answer'))]

    messages, _read_paths, _requests = await _run_agent(responses, stream=True)

    response = messages[1]
    assert isinstance(response, ModelResponse)
    assert [type(part) for part in response.parts] == [ThinkingPart, TextPart]
    assert response.model_name == 'claude-sonnet-5'
    assert 'fallback' not in (response.provider_details or {})
