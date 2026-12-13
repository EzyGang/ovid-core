from dataclasses import replace
from typing import Any

import pytest
from pydantic import JsonValue, TypeAdapter
from pytest_mock import MockerFixture

from ovid_core import InMemoryConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import (
    AuthorizationResult,
    CommandRegistration,
    RequestContext,
    RunSteerRequest,
    StdioCommandRequest,
    create_agent_app,
    create_stdio_server,
)
from ovid_core.server.active_runs import _PrincipalOwner
from ovid_core.server.errors import _ConversationBusyError, _ForkCancelledError
from ovid_core.sessions import BaseSessionHook, ForkDecision, ForkRequest, SessionContext
from tests.server.server_helpers import allow, build_registration, open_server_client
from tests.server.tree_helpers import CONTEXT, allow_all, build_prompt_request, build_tree_runtime, load_entry_ids, run
from tests.support.journal_consumer import PlainHistoryStore


_FRAMES = TypeAdapter(dict[str, Any])
_HEADERS = {'Authorization': 'Bearer allowed'}


class _CancelHook(BaseSessionHook):
    def __init__(self) -> None:
        self.requests: list[tuple[int, ForkRequest]] = []

    async def handle_before_fork(self, context: SessionContext, request: ForkRequest) -> ForkDecision | None:
        self.requests.append((len(context.messages), request))
        return ForkDecision(cancel=True, reason='Branches are locked')


async def _run_two_runs(store: InMemoryConversationStore) -> ConversationId:
    runtime = build_tree_runtime(await build_registration(), store)
    conversation_id = ConversationId.new()
    await run(runtime, build_prompt_request('First.', conversation_id))
    await run(runtime, build_prompt_request('Second.', conversation_id))
    return conversation_id


async def test_http_routes_list_branch_and_fork() -> None:
    store = InMemoryConversationStore()
    conversation_id = await _run_two_runs(store)
    _, first_response, second_prompt, _ = await load_entry_ids(store, conversation_id)
    app = create_agent_app(agents=(await build_registration(),), authorize=allow, store=store)
    path = f'/agents/writer/conversations/{conversation_id}'

    async with open_server_client(app) as client:
        listed = await client.get(f'{path}/tree', headers=_HEADERS)
        branched = await client.post(f'{path}/branch', headers=_HEADERS, json={'entry_id': str(second_prompt)})
        forked = await client.post(f'{path}/fork', headers=_HEADERS, json={'entry_id': str(first_response)})
        missing = await client.post(f'{path}/fork', headers=_HEADERS, json={'entry_id': str(conversation_id)})
        invalid = await client.post(f'{path}/branch', headers=_HEADERS, json={})
        denied = await client.get(f'{path}/tree')

    tree = listed.json()
    assert listed.status_code == 200
    assert [entry['preview'] for entry in tree['entries']] == ['First.', 'Hello server', 'Second.', 'Hello server']
    assert [entry['user_prompt'] for entry in tree['entries']] == [True, False, True, False]
    assert (tree['leaf_id'], tree['origin']) == (str(tree['entries'][3]['id']), None)
    assert branched.json() == {
        'leaf_id': str(first_response),
        'draft': 'Second.',
        'moved': True,
        'abandoned_workspace_tools': [],
    }
    assert forked.json()['leaf_id'] == str(first_response)
    assert forked.json()['pending_prompt'] is False
    assert (missing.status_code, missing.json()['code']) == (404, 'entry_not_found')
    assert (invalid.status_code, denied.status_code) == (422, 403)
    assert (await store.load_tree(conversation_id)).leaf_id == first_response


async def test_http_reports_busy_cancelled_and_unsupported() -> None:
    store = InMemoryConversationStore()
    conversation_id = await _run_two_runs(store)
    first_response = (await load_entry_ids(store, conversation_id))[1]
    hook = _CancelHook()
    registration = replace(await build_registration(), session_hooks=(hook,))
    app = create_agent_app(agents=(registration,), authorize=allow, store=store)
    plain = create_agent_app(agents=(registration,), authorize=allow, store=PlainHistoryStore())
    path = f'/agents/writer/conversations/{conversation_id}'
    body = {'entry_id': str(first_response)}

    async with open_server_client(app) as client:
        cancelled = await client.post(f'{path}/branch', headers=_HEADERS, json=body)
    async with open_server_client(plain) as client:
        unsupported = await client.get(f'{path}/tree', headers=_HEADERS)

    assert (cancelled.status_code, cancelled.json()) == (
        409,
        {'code': 'fork_cancelled', 'message': 'Branches are locked'},
    )
    assert hook.requests == [(4, ForkRequest(entry_id=first_response, mode='branch'))]
    assert (await store.load_tree(conversation_id)).leaf_id != first_response
    assert (unsupported.status_code, unsupported.json()['code']) == (501, 'conversation_tree_unsupported')


async def test_a_hook_cancel_on_a_fork_creates_no_conversation() -> None:
    store = InMemoryConversationStore()
    conversation_id = await _run_two_runs(store)
    first_response = (await load_entry_ids(store, conversation_id))[1]
    registration = replace(await build_registration(), session_hooks=(_CancelHook(),))
    runtime = build_tree_runtime(registration, store)

    with pytest.raises(_ForkCancelledError, match='Branches are locked'):
        await runtime.trees.fork('writer', conversation_id, first_response, CONTEXT)


async def test_an_active_run_or_a_hold_makes_the_conversation_busy() -> None:
    store = InMemoryConversationStore()
    conversation_id = await _run_two_runs(store)
    first_response = (await load_entry_ids(store, conversation_id))[1]
    runtime = build_tree_runtime(await build_registration(), store)

    async with runtime.runs.run('writer') as active:
        runtime.runs.admit(active, conversation_id)
        with pytest.raises(_ConversationBusyError) as during_run:
            await runtime.trees.branch('writer', conversation_id, first_response, CONTEXT)
    with runtime.runs.hold(conversation_id):
        with pytest.raises(_ConversationBusyError) as during_hold:
            await runtime.trees.fork('writer', conversation_id, first_response, CONTEXT)
        with pytest.raises(_ConversationBusyError):
            await run(runtime, build_prompt_request('Third.', conversation_id))

    assert during_run.value.run_id == active.run_id
    assert during_hold.value.run_id is None
    assert str(during_hold.value) == 'Conversation has an active operation'


async def test_a_branch_drops_the_queued_steering_content_of_the_conversation() -> None:
    store = InMemoryConversationStore()
    conversation_id = await _run_two_runs(store)
    first_response = (await load_entry_ids(store, conversation_id))[1]
    runtime = build_tree_runtime(await build_registration(), store)
    async with runtime.runs.run('writer') as ended:
        ended.authorization = AuthorizationResult(allowed=True, principal='tree-user')
        runtime.runs.admit(ended, conversation_id)
    owner = _PrincipalOwner('writer', 'tree-user')
    runtime.runs.steer(ended.run_id, RunSteerRequest(content='Later.', mode='follow_up'), owner)

    await runtime.trees.branch('writer', conversation_id, first_response, CONTEXT)

    async with runtime.runs.run('writer') as active:
        assert runtime.runs.get_pending_content(active, conversation_id).items == ()


async def test_stdio_built_in_commands_list_branch_fork_and_report_typed_errors(mocker: MockerFixture) -> None:
    store = InMemoryConversationStore()
    conversation_id = await _run_two_runs(store)
    _, first_response, second_prompt, _ = await load_entry_ids(store, conversation_id)
    target = {'agent_id': 'writer', 'conversation_id': str(conversation_id)}
    requests = (
        StdioCommandRequest(request_id='tree', command_id='conversation-tree', arguments=target),
        StdioCommandRequest(
            request_id='fork', command_id='conversation-fork', arguments={**target, 'entry_id': str(second_prompt)}
        ),
        StdioCommandRequest(
            request_id='branch',
            command_id='conversation-branch',
            arguments={**target, 'entry_id': str(first_response)},
        ),
        StdioCommandRequest(request_id='invalid', command_id='conversation-fork', arguments=target),
        StdioCommandRequest(
            request_id='missing',
            command_id='conversation-branch',
            arguments={**target, 'entry_id': str(conversation_id)},
        ),
    )
    lines = iter([f'{request.model_dump_json()}\n'.encode() for request in requests])

    async def read(_: int) -> bytes:
        return next(lines, b'')

    writer = mocker.AsyncMock()
    server = create_stdio_server(agents=(await build_registration(),), authorize=allow_all, store=store)
    await server._serve(reader=read, writer=writer)

    frames = {
        frame['request_id']: frame for frame in (_FRAMES.validate_json(call.args[0]) for call in writer.await_args_list)
    }
    tree, fork, branch = (frames[key]['result'] for key in ('tree', 'fork', 'branch'))
    assert [entry['on_path'] for entry in tree['entries']] == [True, True, True, True]
    assert (fork['leaf_id'], fork['pending_prompt']) == (str(second_prompt), True)
    assert (branch['leaf_id'], branch['moved'], branch['draft']) == (str(first_response), True, None)
    assert frames['invalid']['error'] == {'code': 'invalid_request', 'message': 'Command arguments are invalid'}
    assert frames['missing']['error'] == {'code': 'entry_not_found', 'message': 'Conversation entry was not found'}


async def test_stdio_refuses_an_application_command_with_a_built_in_id() -> None:
    async def handle_command(_: RequestContext, __: AuthorizationResult, arguments: JsonValue) -> JsonValue:
        return arguments

    command = CommandRegistration(id='conversation-tree', description='Shadow the built-in.', handler=handle_command)

    with pytest.raises(ValueError, match='built-in command id'):
        create_stdio_server(
            agents=(await build_registration(),),
            authorize=allow_all,
            commands=(command,),
            store=InMemoryConversationStore(),
        )
    assert create_stdio_server(agents=(await build_registration(),), authorize=allow_all, commands=(command,))
