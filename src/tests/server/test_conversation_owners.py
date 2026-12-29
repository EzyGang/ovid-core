import json
from collections.abc import Sequence
from typing import Any

import httpx2
import pytest
from pydantic import JsonValue

from ovid_core import InMemoryConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import (
    AgentRunRequest,
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    StdioCommandRequest,
    create_ag_ui_app,
    create_agent_app,
    create_stdio_server,
)
from ovid_core.tools import ToolCallApproved
from tests.server.server_helpers import build_ag_ui_body, build_registration, open_server_client
from tests.server.tree_helpers import load_entry_ids
from tests.support.stdio_frames import feed_server


class _Owners:
    """The first user of a conversation owns it. The header, or the first part of a command ID, names the user."""

    def __init__(self) -> None:
        self.users: dict[ConversationId, str] = {}

    async def authorize(self, context: RequestContext, resource_id: str) -> AuthorizationResult:
        user = context.get_header('authorization') or resource_id.removeprefix('command:').split('-')[0]
        conversation_id = context.conversation_id
        allowed = conversation_id is None or self.users.setdefault(conversation_id, user) == user
        return AuthorizationResult(allowed=allowed, principal=user)


async def _run(client: httpx2.AsyncClient, user: str, request: AgentRunRequest) -> dict[str, Any]:
    response = await client.post(
        '/agents/writer/events',
        headers={'Authorization': user, 'Content-Type': 'application/json'},
        content=request.model_dump_json(exclude_none=True),
    )
    return json.loads(response.text.split('data: ')[-1])


async def test_a_user_cannot_run_answer_or_resume_the_conversation_of_another_user() -> None:
    owners, store = _Owners(), InMemoryConversationStore()
    app = create_agent_app(agents=(await build_registration(),), authorize=owners.authorize, store=store)

    async with open_server_client(app) as client:
        first = await _run(client, 'alice', AgentRunRequest(prompt='Write.'))
        conversation_id = ConversationId(first['conversation_id'])
        foreign = [
            await _run(client, 'bob', request)
            for request in (
                AgentRunRequest(prompt='What did Alice ask?', conversation_id=conversation_id),
                AgentRunRequest(answers={'call': ToolCallApproved()}, conversation_id=conversation_id),
                AgentRunRequest(resume=True, conversation_id=conversation_id),
            )
        ]
        stored = len(await store.load(conversation_id))
        own = await _run(client, 'alice', AgentRunRequest(prompt='Again.', conversation_id=conversation_id))

    assert owners.users == {conversation_id: 'alice'}
    assert [event.get('code') for event in foreign] == ['forbidden'] * 3
    assert stored == 2
    assert (own['kind'], len(await store.load(conversation_id))) == ('run_result', 4)


async def test_a_user_cannot_list_branch_or_fork_the_conversation_of_another_user_and_owns_a_fork() -> None:
    owners, store = _Owners(), InMemoryConversationStore()
    app = create_agent_app(agents=(await build_registration(),), authorize=owners.authorize, store=store)

    async with open_server_client(app) as client:
        first = await _run(client, 'alice', AgentRunRequest(prompt='Write.'))
        conversation_id = ConversationId(first['conversation_id'])
        entry = {'entry_id': str((await load_entry_ids(store, conversation_id))[-1])}
        path = f'/agents/writer/conversations/{conversation_id}'
        bob, alice = {'Authorization': 'bob'}, {'Authorization': 'alice'}
        foreign = (
            await client.get(f'{path}/tree', headers=bob),
            await client.post(f'{path}/branch', headers=bob, json=entry),
            await client.post(f'{path}/fork', headers=bob, json=entry),
        )
        fork = ConversationId((await client.post(f'{path}/fork', headers=alice, json=entry)).json()['conversation_id'])
        continued = await _run(client, 'bob', AgentRunRequest(prompt='Read.', conversation_id=fork))

    assert [response.status_code for response in foreign] == [403, 403, 403]
    assert owners.users == {conversation_id: 'alice', fork: 'alice'}
    assert continued['code'] == 'forbidden'


async def test_a_fork_that_the_callback_refuses_copies_nothing() -> None:
    store = InMemoryConversationStore()
    checked: list[ConversationId | None] = []

    async def allow_first_conversation(context: RequestContext, _: str) -> AuthorizationResult:
        checked.append(context.conversation_id)
        return AuthorizationResult(allowed=context.conversation_id == checked[0], principal='alice')

    app = create_agent_app(agents=(await build_registration(),), authorize=allow_first_conversation, store=store)
    async with open_server_client(app) as client:
        first = await _run(client, 'alice', AgentRunRequest(prompt='Write.'))
        conversation_id = ConversationId(first['conversation_id'])
        entry = {'entry_id': str((await load_entry_ids(store, conversation_id))[-1])}
        refused = await client.post(f'/agents/writer/conversations/{conversation_id}/fork', json=entry)

    copied = checked[-1]
    assert copied is not None
    assert copied != conversation_id
    assert refused.status_code == 403
    assert await store.load(copied) == ()


async def test_an_ag_ui_thread_belongs_to_its_first_user() -> None:
    owners, store = _Owners(), InMemoryConversationStore()
    app = create_ag_ui_app(agents=(await build_registration(),), authorize=owners.authorize, store=store)

    async with open_server_client(app) as client:
        answers = [
            await client.post('/agents/writer', headers={'Authorization': user}, json=build_ag_ui_body())
            for user in ('alice', 'bob')
        ]

    [conversation_id] = owners.users
    assert ['RUN_ERROR' in answer.text for answer in answers] == [False, True]
    assert len(await store.load(conversation_id)) == 2


@pytest.mark.parametrize('arguments', [None, {}, {'conversation_id': 'invalid'}])
async def test_a_command_without_a_valid_conversation_shows_the_callback_none(arguments: JsonValue) -> None:
    payloads, owners = await _run_commands((arguments,), user='bob')

    assert payloads[0]['result'] == arguments
    assert owners.users == {}


async def test_a_command_cannot_name_the_conversation_of_another_user() -> None:
    arguments: JsonValue = {'conversation_id': str(ConversationId.new())}

    (own,), owners = await _run_commands((arguments,), user='alice')
    (foreign,), _ = await _run_commands((arguments,), user='bob', owners=owners)

    assert own['result'] == arguments
    assert foreign['error']['code'] == 'forbidden'


async def _run_commands(
    arguments: Sequence[JsonValue], *, user: str, owners: _Owners | None = None
) -> tuple[list[dict[str, Any]], _Owners]:
    async def echo(_: RequestContext, __: AuthorizationResult, value: JsonValue) -> JsonValue:
        return value

    owners = owners or _Owners()
    command = CommandRegistration(id=f'{user}-echo', description='Return the arguments.', handler=echo)
    server = create_stdio_server(agents=(), commands=(command,), authorize=owners.authorize)
    requests = [
        StdioCommandRequest(request_id=str(index), command_id=command.id, arguments=value)
        for index, value in enumerate(arguments)
    ]
    return await feed_server(server, *requests, requests[-1].request_id), owners
