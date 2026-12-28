import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pytest
from pydantic import JsonValue

from ovid_core.child_runs import BackgroundChildRuns
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime import ConversationId
from ovid_core.server import ServerEventHub, allow_parent_process, build_task_commands, create_stdio_server
from ovid_core.testing import StdioClient, StdioRequestError, open_stdio_client
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    build_child_agent,
    build_task_call,
    create_background_runs,
    get_child_conversation_id,
    run_parent,
    wait_for_event,
)
from tests.support.deferred_consumer import DangerTool
from tests.support.journal_consumer import TranscriptStore


@asynccontextmanager
async def open_client(background: BackgroundChildRuns | None) -> AsyncGenerator[StdioClient]:
    commands = build_task_commands(background, SecretRedactor((('key', 'secret-value'),)))
    assert all(command.concurrent for command in commands)
    server = create_stdio_server(agents=(), commands=commands, authorize=allow_parent_process)
    async with open_stdio_client(server.run) as client:
        yield client


async def test_the_commands_answer_a_waiting_task_once_and_only_in_its_conversation() -> None:
    store, hub, tool = TranscriptStore(), ServerEventHub(), DangerTool()
    background, events = create_background_runs(store, events=hub), hub.subscribe()
    conversation_id = ConversationId.new()
    child_id = get_child_conversation_id(conversation_id, 'b1')
    parent = StepModel((build_task_call('Use secret-value.', call_id='b1', background=True),))
    child = ChildModel(('danger', {'value': 1}, 'c1'), answer='has secret-value')
    agent = await build_child_agent(parent, child, store, child_tools=(tool,), background=background)
    await run_parent(agent, store, conversation_id)
    await wait_for_event(events, 'child_run.deferred')
    own: JsonValue = {'conversation_id': str(conversation_id)}
    task: dict[str, JsonValue] = {**own, 'id': str(child_id)}
    foreign: dict[str, JsonValue] = {'conversation_id': str(ConversationId.new()), 'id': str(child_id)}

    async with open_client(background) as client:
        for command_id, arguments in (('task-answer', {**foreign, 'approved': True}), ('task-cancel', foreign)):
            with pytest.raises(StdioRequestError, match='command_failed: Command execution failed'):
                await client.run_command(command_id, arguments)
        waiting = await client.run_command('tasks-list', own)
        answers = await asyncio.gather(
            *(client.run_command('task-answer', {**task, 'approved': True}) for _ in range(2)), return_exceptions=True
        )
        await wait_for_event(events, 'child_run.finished')
        ended = await client.run_command('tasks-list', own)
        cancelled = await client.run_command('task-cancel', task)

    [first, second] = [listed['tasks'][0] for listed in (waiting, ended)]
    assert (first['state'], first['title'], first['output'], first['id']) == (
        'deferred',
        'Read one file',
        None,
        str(child_id),
    )
    assert (second['state'], second['tool_calls'], second['last_tool']) == ('completed', 1, 'danger')
    assert (second['prompt'], second['output']) == ('Use [secret: key].', 'child has [secret: key]')
    assert answers[0] == {'id': str(child_id), 'approved': True}
    assert isinstance(answers[1], StdioRequestError) and answers[1].error.code == 'command_failed'
    assert (cancelled, len(tool.calls)) == ({'cancelled': 0}, 1)


async def test_a_cancel_ends_one_task_or_each_task_of_the_conversation() -> None:
    store, child = TranscriptStore(), ChildModel(stall=True)
    background, conversation_id = create_background_runs(store), ConversationId.new()
    calls = tuple(build_task_call('Read.', call_id=f'b{index}', background=True) for index in range(3))
    await run_parent(
        await build_child_agent(StepModel(calls), child, store, background=background), store, conversation_id
    )
    own: dict[str, JsonValue] = {'conversation_id': str(conversation_id)}
    first = {**own, 'id': str(get_child_conversation_id(conversation_id, 'b0'))}

    async with open_client(background) as client:
        assert await client.run_command('task-cancel', first) == {'cancelled': 1}
        assert await client.run_command('task-cancel', {**own, 'all': True}) == {'cancelled': 2}


async def test_a_task_of_an_earlier_process_has_no_elapsed_time_and_no_open_secret() -> None:
    store, conversation_id = TranscriptStore(), ConversationId.new()
    earlier = create_background_runs(store)
    parent = StepModel((build_task_call(f'{"x" * 190} secret-value', call_id='b1', background=True),))
    agent = await build_child_agent(parent, ChildModel(answer='secret-value'), store, background=earlier)
    await run_parent(agent, store, conversation_id)
    await earlier.collect(conversation_id, get_child_conversation_id(conversation_id, 'b1'), wait_seconds=5)

    async with open_client(create_background_runs(store)) as client:
        listed = await client.run_command('tasks-list', {'conversation_id': str(conversation_id)})

    [task] = listed['tasks']
    assert (task['state'], task['elapsed_seconds'], task['output']) == ('completed', 0, 'child [secret: key]')
    assert task['prompt'].endswith('x [secret: key]')


async def test_a_server_without_background_tasks_has_the_same_commands() -> None:
    task: dict[str, JsonValue] = {'conversation_id': str(ConversationId.new()), 'id': str(ConversationId.new())}

    async with open_client(None) as client:
        assert await client.run_command('tasks-list', {'conversation_id': task['conversation_id']}) == {'tasks': []}
        assert await client.run_command('task-cancel', task) == {'cancelled': 0}
        with pytest.raises(StdioRequestError, match='command_failed'):
            await client.run_command('task-answer', {**task, 'approved': True})
