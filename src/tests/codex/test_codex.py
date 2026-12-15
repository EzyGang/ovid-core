import json
import time

import httpx2
import pytest
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

from ovid_core import ModelResolutionError
from ovid_core.adapters.pydantic_ai import CodexSubscriptionModelFactory
from ovid_core.authentication import create_codex_subscription_provider_definition
from ovid_core.codex import CodexAuth
from ovid_core.config import ModelConfig
from tests.support.helpers import MemoryTokenStore, create_oauth_client, make_codex_tokens, parse_json_body


@pytest.mark.asyncio
async def test_subscription_factory_runs_stateless_responses_and_retries_unauthorized() -> None:
    backend_requests: list[httpx2.Request] = []
    response_requests: list[httpx2.Request] = []
    refreshed = make_codex_tokens(suffix='new')

    def handle_oauth_request(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                'id_token': refreshed.id_token.get_secret_value(),
                'access_token': refreshed.access_token.get_secret_value(),
                'refresh_token': refreshed.refresh_token.get_secret_value(),
            },
        )

    def handle_backend_request(request: httpx2.Request) -> httpx2.Response:
        backend_requests.append(request)
        if request.url.path.endswith('/models'):
            return httpx2.Response(
                200,
                json={
                    'models': [
                        {
                            'slug': 'gpt-5-codex',
                            'base_instructions': 'approved-codex-instructions',
                            'context_window': 272_000,
                        }
                    ]
                },
            )
        response_requests.append(request)
        if len(response_requests) == 1:
            return httpx2.Response(401, json={'error': 'expired bearer-secret'})
        response = {
            'id': 'resp_1',
            'created_at': time.time(),
            'model': 'gpt-5-codex',
            'object': 'response',
            'output': [],
            'parallel_tool_calls': True,
            'tool_choice': 'auto',
            'tools': [],
            'status': 'completed',
        }
        events = (
            {'type': 'response.created', 'sequence_number': 0, 'response': response},
            {
                'type': 'response.output_text.delta',
                'sequence_number': 1,
                'item_id': 'message_1',
                'output_index': 0,
                'content_index': 0,
                'delta': 'subscription works',
                'logprobs': [],
            },
            {'type': 'response.completed', 'sequence_number': 2, 'response': response},
        )
        content = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)

        return httpx2.Response(200, text=content, headers={'content-type': 'text/event-stream'})

    store = MemoryTokenStore(make_codex_tokens())
    async with create_oauth_client(handle_oauth_request) as oauth_http_client:
        async with CodexAuth(store=store, http_client=oauth_http_client) as auth:
            factory = CodexSubscriptionModelFactory(
                auth=auth,
                backend_transport=httpx2.MockTransport(handle_backend_request),
            )
            definition = create_codex_subscription_provider_definition(
                auth=auth,
                store=store,
                http_client=oauth_http_client,
                model_factory=factory,
            )
            options = await definition.fetch_models()
            model_config = ModelConfig(provider='codex-subscription', model='gpt-5-codex')
            handle = await factory.build(model_id='codex', config=model_config)
            cached_handle = await factory.build(model_id='codex-cached', config=model_config)
            async with handle._runtime, cached_handle._runtime:
                agent = Agent(handle._runtime, instructions='custom-agent-guidance')
                result = await agent.run('hello')
                repeated = await agent.run('again', message_history=result.all_messages())
                plain = await Agent(handle._runtime).run('without custom instructions')
                streaming_agent = Agent(
                    handle._runtime,
                    model_settings=OpenAIResponsesModelSettings(openai_store=True),
                )
                async with streaming_agent.run_stream('stream directly') as streamed:
                    streamed_output = await streamed.get_output()

    assert options.value == 'codex-subscription'
    assert tuple(model.value for model in options.models) == ('gpt-5-codex',)
    assert handle.context_window == 272_000
    assert handle.capabilities.input_token_counting
    assert cached_handle.context_window == 272_000
    assert result.output == 'subscription works'
    assert repeated.output == 'subscription works'
    assert plain.output == 'subscription works'
    assert streamed_output == 'subscription works'
    assert len(backend_requests) == 6
    assert backend_requests[0].url.path.endswith('/models')
    assert len(response_requests) == 5
    first_body = parse_json_body(response_requests[0])
    assert 'instructions' not in first_body
    assert first_body['store'] is False
    assert first_body['include'] == ['reasoning.encrypted_content']
    assert first_body['input'][:2] == [
        {'role': 'developer', 'content': 'approved-codex-instructions'},
        {'role': 'developer', 'content': 'custom-agent-guidance'},
    ]
    assert parse_json_body(response_requests[2])['input'] != parse_json_body(response_requests[1])['input']
    plain_body = parse_json_body(response_requests[3])
    assert 'instructions' not in plain_body
    assert plain_body['input'][0] == {'role': 'developer', 'content': 'approved-codex-instructions'}
    assert plain_body['input'][1]['role'] == 'user'
    assert parse_json_body(response_requests[4])['store'] is False
    assert backend_requests[0].url.params['client_version'] == '0.0.0'
    assert response_requests[0].headers['chatgpt-account-id'] == 'account-1'
    assert response_requests[1].headers['authorization'].endswith(refreshed.access_token.get_secret_value())


@pytest.mark.asyncio
async def test_factory_delegates_non_subscription_models_and_rejects_stateful_settings() -> None:
    store = MemoryTokenStore(make_codex_tokens())
    async with create_oauth_client(lambda request: httpx2.Response(500)) as client:
        async with CodexAuth(store=store, http_client=client) as auth:
            factory = CodexSubscriptionModelFactory(auth=auth)
            delegated = await factory.build(model_id='test', config=ModelConfig(provider='test', model='test'))
            with pytest.raises(ModelResolutionError) as captured:
                await factory.build(
                    model_id='unsafe',
                    config=ModelConfig(
                        provider='codex-subscription',
                        model='gpt-5-codex',
                        settings={'openai_previous_response_id': 'secret-response'},
                    ),
                )

    assert isinstance(delegated._runtime, Model)
    assert 'secret-response' not in repr(captured.value)


@pytest.mark.asyncio
async def test_subscription_provider_options_reject_empty_catalog() -> None:
    store = MemoryTokenStore(make_codex_tokens())
    async with create_oauth_client(lambda _request: httpx2.Response(500)) as client:
        async with CodexAuth(store=store, http_client=client) as auth:
            factory = CodexSubscriptionModelFactory(
                auth=auth,
                backend_transport=httpx2.MockTransport(lambda _request: httpx2.Response(200, json={'models': []})),
            )

            with pytest.raises(ModelResolutionError):
                await factory.load_provider_options()
