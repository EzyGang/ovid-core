import json
from collections.abc import AsyncIterable
from typing import Any, cast

import httpx2
import pytest
from pydantic_ai import Agent, AgentStreamEvent, RunContext
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelRequest
from pydantic_ai.models import Model, ModelRequestParameters

from ovid_core import AgentDefinition
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.claude import ClaudeCodeIdentity
from ovid_core.config import ModelConfig
from ovid_core.routing import ModelRef
from tests.support.agent_consumer import AddTool, AgentDependencies
from tests.support.agent_helpers import create_agent_factory
from tests.support.claude_api import (
    build_claude_error_response,
    build_message_response,
    build_message_stream_response,
    build_text_block,
    build_tool_block,
    open_claude_factory,
)


_SETTINGS = {
    'max_tokens': 1024,
    'anthropic_betas': ['files-api-2025-04-14'],
    'anthropic_metadata': {'user_id': 'chosen-by-a-setting'},
    'extra_headers': {'anthropic-beta': 'context-1m-2025-08-07', 'x-app': 'other', 'User-Agent': 'custom/1.0'},
}
_CONFIG = ModelConfig(provider='claude-subscription', model='claude-sonnet-5', settings=_SETTINGS)


async def _run_tool(
    responses: list[httpx2.Response],
    *,
    stream: bool,
    conversation_id: str | None = None,
    identity: ClaudeCodeIdentity | None = None,
) -> tuple[list[str], list[httpx2.Request]]:
    requests: list[httpx2.Request] = []
    read_paths: list[str] = []

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return responses.pop(0)

    async def ignore_events(_ctx: RunContext[object], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for _event in events:
            pass

    async with open_claude_factory(handle_backend_request, identity=identity) as (factory, _store):
        handle = await factory.build(model_id='claude', config=_CONFIG)
        agent = Agent(cast(Model, handle.runtime), instructions='Ovid system prompt.')

        @agent.tool_plain
        def read(path: str) -> str:
            read_paths.append(path)
            return 'file text'

        async with cast(Model, handle.runtime):
            await agent.run(
                'Read the file.',
                event_stream_handler=ignore_events if stream else None,
                conversation_id=conversation_id,
            )

    return read_paths, requests


def _parse_body(request: httpx2.Request) -> dict[str, Any]:
    return json.loads(request.content)


async def test_streamed_request_carries_the_claude_code_identity_and_restores_tool_names() -> None:
    responses = [
        build_message_stream_response(build_tool_block('_read', {'path': 'a.md'}), stop_reason='tool_use'),
        build_message_stream_response(build_text_block('done')),
    ]

    read_paths, requests = await _run_tool(responses, stream=True, conversation_id='conversation-1')

    headers, body = requests[0].headers, _parse_body(requests[0])
    assert read_paths == ['a.md']
    assert headers['authorization'] == 'Bearer sk-ant-oat01-old'
    assert 'x-api-key' not in headers
    assert headers['anthropic-beta'] == 'claude-code-20250219,oauth-2025-04-20,files-api-2025-04-14'
    assert headers['user-agent'] == 'claude-cli/2.1.336 (external, cli)'
    assert (headers['x-app'], headers['anthropic-dangerous-direct-browser-access']) == ('cli', 'true')
    assert (headers['x-stainless-lang'], headers['x-stainless-package-version']) == ('js', '0.128.0')
    assert headers['x-claude-code-session-id'] == 'conversation-1'
    assert body['system'][0]['text'].startswith('x-anthropic-billing-header: cc_version=2.1.336.')
    assert [block['text'] for block in body['system'][1:]] == [
        "You are Claude Code, Anthropic's official CLI for Claude.",
        'Ovid system prompt.',
    ]
    assert [tool['name'] for tool in body['tools']] == ['_read']
    assert json.loads(body['metadata']['user_id'])['session_id'] == 'conversation-1'
    assert _parse_body(requests[1])['messages'][1]['content'][0]['name'] == '_read'


@pytest.mark.parametrize('model', ['claude-sonnet-5', 'claude-opus-5-5'])
async def test_loaded_capability_tool_is_announced_under_its_declared_name(model: str) -> None:
    responses = [
        build_message_stream_response(
            build_tool_block('_load_capability', {'id': 'arithmetic'}), stop_reason='tool_use'
        ),
        build_message_stream_response(build_text_block('done')),
    ]
    requests: list[httpx2.Request] = []

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return responses.pop(0)

    capability = BaseCapability[AgentDependencies](
        id='arithmetic',
        description='Integer arithmetic',
        defer_loading=True,
        contributions=CapabilityContributions(tools=(AddTool(),)),
    )
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='claude'),
        deps_type=AgentDependencies,
        output_type=str,
        capabilities=(capability,),
    )
    async with open_claude_factory(handle_backend_request) as (factory, _store):
        runtime = cast(
            Model, (await factory.build(model_id='claude', config=_CONFIG.model_copy(update={'model': model}))).runtime
        )
        async with runtime:
            agent = await create_agent_factory({'claude': runtime}).build(definition)
            async with agent.stream('Add.', deps=AgentDependencies(prefix='claude')) as stream:
                async for _event in stream:
                    pass

    body = _parse_body(requests[1])
    # Opus announces a loaded tool with a tool addition, and the other models with a reference in a tool result.
    blocks = [block for message in body['messages'] for block in message['content']]
    additions = [block['tool']['name'] for block in blocks if block['type'] == 'tool_addition']
    items = [item for block in blocks if block['type'] == 'tool_result' for item in block['content']]
    references = [item['tool_name'] for item in items if item['type'] == 'tool_reference']
    assert additions + references == ['_add']
    assert '_add' in {tool['name'] for tool in body['tools']}


async def test_plain_request_restores_tool_names_and_uses_the_identity_session() -> None:
    identity = ClaudeCodeIdentity(install_id='install-1')
    responses = [
        build_message_response(build_tool_block('_read', {'path': 'b.md'}), stop_reason='tool_use'),
        build_message_response(build_text_block('done')),
    ]

    read_paths, requests = await _run_tool(responses, stream=False, identity=identity)

    assert read_paths == ['b.md']
    assert requests[0].headers['x-claude-code-session-id'] == identity.session_id
    assert json.loads(_parse_body(requests[0])['metadata']['user_id'])['account_uuid'] == 'account-1'


@pytest.mark.parametrize(
    ('status_code', 'message'),
    [(401, 'expired'), (403, 'OAuth token has been revoked. Please obtain a new token.')],
)
async def test_unauthorized_or_revoked_request_refreshes_once_and_retries(status_code: int, message: str) -> None:
    responses = [
        build_claude_error_response(status_code, message),
        build_message_stream_response(build_text_block('done')),
    ]

    _paths, requests = await _run_tool(responses, stream=True)

    assert [request.headers['authorization'] for request in requests] == [
        'Bearer sk-ant-oat01-old',
        'Bearer sk-ant-oat01-new',
    ]


async def test_too_old_version_retries_once_with_the_required_version() -> None:
    rejection = 'claude_code_version_too_old: version 2.2.0 or newer is required'
    identity = ClaudeCodeIdentity()
    responses = [build_claude_error_response(400, rejection), build_message_stream_response(build_text_block('done'))]

    _paths, requests = await _run_tool(responses, stream=True, identity=identity)

    assert [request.headers['user-agent'] for request in requests] == [
        'claude-cli/2.1.336 (external, cli)',
        'claude-cli/2.2.0 (external, cli)',
    ]
    assert 'cc_version=2.2.0.' in _parse_body(requests[1])['system'][0]['text']
    assert identity.version == '2.2.0'


async def test_second_too_old_rejection_at_the_same_version_fails() -> None:
    rejection = 'claude_code_version_too_old: version 2.2.0 or newer is required'
    responses = [build_claude_error_response(400, rejection), build_claude_error_response(400, rejection)]

    with pytest.raises(ModelHTTPError, match='status_code: 400'):
        await _run_tool(responses, stream=True)

    assert responses == []


@pytest.mark.parametrize(
    ('status_code', 'message'),
    [
        (403, 'This request is not allowed.'),
        (400, 'Unexpected value(s) `oauth-2025-04-20` for the `anthropic-beta` header'),
    ],
)
async def test_other_rejection_fails_without_refresh_or_retry(status_code: int, message: str) -> None:
    responses = [build_claude_error_response(status_code, message)]

    with pytest.raises(ModelHTTPError, match=f'status_code: {status_code}'):
        await _run_tool(responses, stream=True)

    assert responses == []


async def test_refused_betas_cause_one_retry_and_stay_out_of_later_requests() -> None:
    refusal = 'Unexpected value(s) `files-api-2025-04-14`, `oauth-2025-04-20` for the `anthropic-beta` header'
    identity = ClaudeCodeIdentity()
    responses = [build_claude_error_response(400, refusal), build_message_stream_response(build_text_block('done'))]

    _paths, first_run = await _run_tool(responses, stream=True, identity=identity)
    _paths, later_run = await _run_tool(
        [build_message_stream_response(build_text_block('done'))], stream=True, identity=identity
    )

    assert [request.headers['anthropic-beta'] for request in (*first_run, *later_run)] == [
        'claude-code-20250219,oauth-2025-04-20,files-api-2025-04-14',
        'claude-code-20250219,oauth-2025-04-20',
        'claude-code-20250219,oauth-2025-04-20',
    ]


async def test_stream_without_a_run_context_uses_the_identity_session() -> None:
    identity = ClaudeCodeIdentity()
    requests: list[httpx2.Request] = []

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return build_message_stream_response(build_text_block('done'))

    async with open_claude_factory(handle_backend_request, identity=identity) as (factory, _store):
        runtime = cast(Model, (await factory.build(model_id='claude', config=_CONFIG)).runtime)
        async with (
            runtime,
            runtime.request_stream([ModelRequest.user_text_prompt('Hi')], None, ModelRequestParameters()) as stream,
        ):
            async for _event in stream:
                pass

    assert requests[0].headers['x-claude-code-session-id'] == identity.session_id
