import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

import httpx2
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from ovid_core import AgentRunPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.server import (
    AgentRegistration,
    AgentRunRequest,
    AuthorizationResult,
    RequestContext,
    ServerConfig,
    allow_parent_process,
)
from ovid_core.server.contracts import ASGIApplication
from ovid_core.server.runtime import _AgentServerRuntime
from ovid_core.server.stdio_connection import _StdioConnection, _StdioWrite
from tests.support.agent_consumer import AgentDependencies, build_text_definition
from tests.support.agent_helpers import create_agent_factory


ALLOWED = {'Authorization': 'Bearer allowed'}


def build_connection(runtime: _AgentServerRuntime, writer: _StdioWrite, tasks: asyncio.TaskGroup) -> _StdioConnection:
    return _StdioConnection(
        commands={},
        builtins={},
        authorize=allow_parent_process,
        config=ServerConfig(),
        runtime=runtime,
        writer=writer,
        tasks=tasks,
    )


@asynccontextmanager
async def open_server_client(app: ASGIApplication) -> AsyncGenerator[httpx2.AsyncClient]:
    transport = httpx2.ASGITransport(app=app)

    async with httpx2.AsyncClient(transport=transport, base_url='http://test') as client:
        yield client


async def post_run(client: httpx2.AsyncClient, request: AgentRunRequest) -> list[dict[str, Any]]:
    """Send a run to the agent `writer` and return its events."""
    response = await client.post(
        '/agents/writer/events',
        headers={**ALLOWED, 'Content-Type': 'application/json'},
        content=request.model_dump_json(exclude_none=True),
    )

    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


def build_ag_ui_body(**overrides: object) -> dict[str, object]:
    return {
        'threadId': 'thread-1',
        'runId': 'client-run',
        'state': {},
        'messages': [{'id': 'user', 'role': 'user', 'content': 'Write.'}],
        'tools': [],
        'context': [],
        'forwardedProps': {},
        **overrides,
    }


async def stream_text(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    del messages, info
    yield 'Hello'
    yield ' server'


def respond_with_text(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
    del messages, info

    return ModelResponse(parts=[TextPart(content='Hello server')])


async def build_dependencies(context: RequestContext, authorization: AuthorizationResult) -> AgentDependencies:
    return AgentDependencies(prefix=f'{authorization.principal}:{context.method}')


async def allow(context: RequestContext, agent_id: str) -> AuthorizationResult:
    del agent_id

    return AuthorizationResult(allowed=context.get_header('authorization') == 'Bearer allowed', principal='user-1')


async def build_registration(
    *,
    policy: AgentRunPolicy = AgentRunPolicy(),
    model: FunctionModel | None = None,
    redactor: SecretRedactor | None = None,
) -> AgentRegistration[AgentDependencies, str]:
    model = model or FunctionModel(function=respond_with_text, stream_function=stream_text, model_name='server')
    definition = replace(build_text_definition(), policy=policy, redactor=redactor)
    agent = await create_agent_factory({'primary': model}).build(definition)

    return AgentRegistration(
        id='writer',
        description='Write a short response.',
        agent=agent,
        dependencies=build_dependencies,
    )
