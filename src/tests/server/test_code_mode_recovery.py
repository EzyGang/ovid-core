from collections.abc import Sequence

import pytest

from ovid_core import InMemoryConversationStore
from ovid_core.capabilities import CodeModeCapabilityConfig, ProviderCapability
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRegistration, StdioRunRequest
from ovid_core.tools import InterruptedRunResume
from tests.server.server_helpers import build_dependencies
from tests.support.agent_consumer import AgentDependencies
from tests.support.deferred_consumer import RecordingTool, ScriptedModel, build_deferred_agent
from tests.support.journal_consumer import ReadSnapshotTool, SnapshotTool
from tests.support.partial_consumer import open_stdio_session
from tests.support.resume_consumer import (
    UNKNOWN,
    WriteTool,
    build_prompt_request,
    build_resume_request,
    get_outcomes,
    get_returns,
)


_CONVERSATION_ID = ConversationId.new()
_LISTED = f'{UNKNOWN.format("run_code")}\nTool calls made before the process stopped:\n- write: finished'
_TWO_CHANGES = 'write(value=1)\nwrite(value=2)'


async def _build_registration(code: str, tools: Sequence[RecordingTool]) -> AgentRegistration[AgentDependencies, str]:
    model = ScriptedModel(('run_code', {'code': code}, 'rc1'), ('look', {'value': 3}, 'c2'))
    code_mode = ProviderCapability[AgentDependencies](
        id='code_mode', config=CodeModeCapabilityConfig(tools='no_approval')
    )
    agent = await build_deferred_agent(model, tools, capabilities=(code_mode,))

    return AgentRegistration(id='writer', description='Write.', agent=agent, dependencies=build_dependencies)


@pytest.mark.parametrize(
    'request_after_stop',
    [build_prompt_request('r2', _CONVERSATION_ID, 'Again.'), build_resume_request('r2', _CONVERSATION_ID)],
    ids=['prompt', 'resume'],
)
async def test_a_script_that_stopped_between_two_changes_never_runs_again(request_after_stop: StdioRunRequest) -> None:
    store = InMemoryConversationStore()
    write = SnapshotTool(store)
    registration = await _build_registration(_TWO_CHANGES, (write, ReadSnapshotTool(store)))

    await open_stdio_session(registration, store, build_prompt_request('r1', _CONVERSATION_ID, 'Go.'), 'r1')
    disk = write.snapshot
    assert disk is not None
    frames = await open_stdio_session(registration, disk, request_after_stop, 'r2')

    assert get_outcomes(frames) == ['done']
    assert [value for value, _ in write.calls] == [1, 2]
    assert get_returns(await disk.load(_CONVERSATION_ID)) == [
        ('rc1', f'{_LISTED}\n- write: did not finish'),
        ('c2', '[Recovery: look did not run.]'),
    ]


async def test_a_script_without_a_result_in_the_history_never_runs_again() -> None:
    store = InMemoryConversationStore()
    write = SnapshotTool(store)
    registration = await _build_registration(_TWO_CHANGES, (write, ReadSnapshotTool(store)))
    await open_stdio_session(registration, store, build_prompt_request('r1', _CONVERSATION_ID, 'Go.'), 'r1')
    disk = write.snapshot
    assert disk is not None

    result = await registration.agent.run(
        resume=InterruptedRunResume(),
        deps=AgentDependencies(prefix='resume'),
        messages=await disk.load(_CONVERSATION_ID),
    )

    assert [value for value, _ in write.calls] == [1, 2]
    assert get_returns(result.history) == [('rc1', UNKNOWN.format('run_code')), ('c2', 'look 3')]


async def test_a_resume_that_repeats_a_later_read_keeps_the_calls_of_the_finished_script() -> None:
    store = InMemoryConversationStore()
    look, write = ReadSnapshotTool(store), WriteTool()
    registration = await _build_registration('write(value=1)', (look, write))

    await open_stdio_session(registration, store, build_prompt_request('r1', _CONVERSATION_ID, 'Go.'), 'r1')
    disk = look.snapshot
    assert disk is not None
    await open_stdio_session(registration, disk, build_resume_request('r2', _CONVERSATION_ID), 'r2')

    assert [value for value, _ in write.calls] == [1]
    assert get_returns(await disk.load(_CONVERSATION_ID)) == [('rc1', _LISTED), ('c2', 'look 3')]
