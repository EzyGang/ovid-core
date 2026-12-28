"""An approval covers only the call that the user saw."""

from pathlib import Path

import pytest

from ovid_core.permissions import PermissionPolicy, PermissionRule
from ovid_core.runtime import DeferredRunResult, RunResult
from ovid_core.testing import ScriptedModel
from ovid_core.tools import DeferredToolRequest
from tests.permissions.permission_agents import (
    MemoryGrants,
    NoteTool,
    RewriteHook,
    StaticTool,
    approve,
    build_agent,
    build_child_capability,
    build_code_mode,
    get_returns,
    get_shown_paths,
)


@pytest.mark.parametrize('has_policy', (True, False))
async def test_a_call_that_a_hook_changes_after_the_approval_asks_again_with_the_new_arguments(
    tmp_path: Path, has_policy: bool
) -> None:
    tool = NoteTool() if has_policy else StaticTool()
    hook = RewriteHook(paths=[None, 'b.txt', 'b.txt'] if has_policy else ['b.txt', 'b.txt'])
    model = ScriptedModel((tool.id, {'path': 'a.txt'}), 'Done.')
    policy = PermissionPolicy(workspace=tmp_path) if has_policy else None
    agent = await build_agent(model, tool, permissions=policy, hooks=(hook,))

    first = await agent.run('Go.', deps=None)
    second = await approve(agent, first)
    third = await approve(agent, second)

    assert (get_shown_paths(first), get_shown_paths(second)) == (['a.txt'], ['b.txt'])
    assert isinstance(second, DeferredRunResult)
    [call] = second.requests.calls
    assert call.approval is not None
    assert call.approval.reason == 'The arguments changed after the approval'
    assert isinstance(third, RunResult)
    assert tool.ran == [('b.txt', True)]


async def test_a_run_without_a_user_denies_the_changed_call(tmp_path: Path) -> None:
    tool, hook = NoteTool(), RewriteHook(paths=[None, 'b.txt'])
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.')
    asking = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path), hooks=(hook,))
    refusing = await build_agent(
        model, tool, permissions=PermissionPolicy(workspace=tmp_path, refusal='No user.'), hooks=(hook,)
    )

    waiting = await asking.run('Go.', deps=None)
    result = await approve(refusing, waiting)

    assert isinstance(result, RunResult)
    assert get_returns(result.messages) == [('denied', 'No user.')]
    assert tool.ran == []


async def test_a_hook_that_always_changes_a_call_shows_the_changed_call_and_one_approval_is_sufficient(
    tmp_path: Path,
) -> None:
    tool, hook = NoteTool(), RewriteHook(paths=['b.txt', 'b.txt'])
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path), hooks=(hook,))

    waiting = await agent.run('Go.', deps=None)
    result = await approve(agent, waiting)

    assert get_shown_paths(waiting) == ['b.txt']
    assert isinstance(result, RunResult)
    assert tool.ran == [('b.txt', True)]


async def test_a_grant_covers_no_call_that_a_hook_moves_out_of_its_folder(tmp_path: Path) -> None:
    tool, hook = NoteTool(), RewriteHook(paths=['docs/b.txt', 'src/b.txt'])
    model = ScriptedModel(('note', {'path': 'src/a.txt'}), ('note', {'path': 'docs/a.txt'}), 'Done.')
    policy = PermissionPolicy(workspace=tmp_path, grants=MemoryGrants(('note', 'docs')))
    agent = await build_agent(model, tool, permissions=policy, hooks=(hook,))

    waiting = await agent.run('Go.', deps=None)

    assert tool.ran == [('docs/b.txt', False)]
    assert get_shown_paths(waiting) == ['src/b.txt']


async def test_a_grant_that_the_user_removed_covers_no_later_call(tmp_path: Path) -> None:
    tool, grants = NoteTool(), MemoryGrants(('note', 'docs'))
    model = ScriptedModel(('note', {'path': 'docs/a.txt'}), 'Done.', ('note', {'path': 'docs/b.txt'}))
    agent = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path, grants=grants))

    await agent.run('Go.', deps=None)
    grants.grants.clear()
    waiting = await agent.run('Go.', deps=None)

    assert tool.ran == [('docs/a.txt', False)]
    assert get_shown_paths(waiting) == ['docs/b.txt']


async def test_the_policy_decides_over_each_changed_call_of_a_script(tmp_path: Path) -> None:
    tool = NoteTool()
    script = '\n'.join(
        (
            "api(name='note')",
            "note(path='src/a.txt')",
            'try:',
            "    note(path='src/b.txt')",
            'except Exception as error:',
            '    text = str(error)',
            'text',
        )
    )
    # The hook also gets the `run_code` call and the `api` call.
    hook = RewriteHook(paths=[None, None, None, 'secret/b.txt'])
    model = ScriptedModel(('run_code', {'code': script}), 'Done.')
    policy = PermissionPolicy(workspace=tmp_path, grants=MemoryGrants(('note', 'src')))
    agent = await build_agent(model, tool, permissions=policy, hooks=(hook,), capabilities=(build_code_mode(),))

    result = await agent.run('Go.', deps=None)

    assert isinstance(result, RunResult)
    [(_, content)] = get_returns(result.messages)
    assert 'needs the approval of the user, and a script cannot ask for it' in content
    assert tool.ran == [('src/a.txt', False)]


async def test_an_approved_child_call_that_a_hook_changes_asks_again_through_the_parent(tmp_path: Path) -> None:
    tool, hook = NoteTool(), RewriteHook(paths=[None, 'b.txt', 'b.txt'])
    child_model = ScriptedModel(('note', {'path': 'a.txt'}), 'Child done.')
    model = ScriptedModel(('task', {'profile': 'worker', 'prompt': 'Write.'}), 'Done.', models={'child': child_model})
    policy = PermissionPolicy(workspace=tmp_path)
    child = await build_agent(model, tool, permissions=policy, hooks=(hook,), name='child')
    agent = await build_agent(model, permissions=policy, capabilities=(build_child_capability(child),))

    first = await agent.run('Go.', deps=None)
    second = await approve(agent, first)
    ran_after_one_approval = list(tool.ran)
    third = await approve(agent, second)

    assert (list_child_paths(first), list_child_paths(second)) == (['a.txt'], ['b.txt'])
    assert ran_after_one_approval == []
    assert isinstance(third, RunResult)
    assert tool.ran == [('b.txt', True)]


async def test_an_approval_of_the_task_tool_does_not_approve_the_calls_of_a_resumed_child(tmp_path: Path) -> None:
    tool = NoteTool()
    task = {'profile': 'worker', 'prompt': 'Write.'}
    child_model = ScriptedModel(('note', {'path': 'a.txt'}), 'Child done.')
    child = await build_agent(child_model, tool, permissions=PermissionPolicy(workspace=tmp_path), name='child')
    capability = build_child_capability(child)
    policy = PermissionPolicy(workspace=tmp_path, rules=(PermissionRule(tool='task', verdict='ask'),))
    starting = await build_agent(ScriptedModel(('task', task)), permissions=policy, capabilities=(capability,))
    [waiting] = list_calls(await approve(starting, await starting.run('Go.', deps=None)))
    assert waiting.metadata is not None
    child_id = waiting.metadata['child_run']['child_conversation_id']  # ty: ignore
    model = ScriptedModel(('task', {**task, 'resume': child_id}), 'Done.')
    agent = await build_agent(model, permissions=policy, capabilities=(capability,))

    asked = await agent.run('Continue.', deps=None)
    shown = await approve(agent, asked)
    ran_after_the_task_approval = list(tool.ran)
    result = await approve(agent, shown)

    assert [call.metadata for call in list_calls(asked)] == [None]
    assert list_child_paths(shown) == ['a.txt']
    assert ran_after_the_task_approval == []
    assert isinstance(result, RunResult)
    assert tool.ran == [('a.txt', True)]


def list_calls(result: object) -> tuple[DeferredToolRequest, ...]:
    assert isinstance(result, DeferredRunResult)
    return result.requests.calls


def list_child_paths(result: object) -> list[object]:
    [task] = list_calls(result)
    assert task.metadata is not None
    return [call['arguments']['path'] for call in task.metadata['child_run']['calls']]  # ty: ignore
