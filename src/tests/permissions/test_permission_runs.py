from pathlib import Path

import pytest
from pydantic_ai.capabilities import Capability
from pydantic_ai.toolsets import FunctionToolset

from ovid_core.adapters.pydantic_ai import wrap_pydantic_ai_capability
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.errors import ToolApprovalRequired, ToolExecutionError
from ovid_core.hooks import BaseToolHook, ToolCall
from ovid_core.permissions import ApprovalMode, PermissionPolicy, PermissionRule, SessionAnswers
from ovid_core.runtime import DeferredRunResult, RunResult
from ovid_core.testing import ScriptedModel
from ovid_core.tools import CallAccess, ToolExecutionContext, ToolResult
from tests.permissions.permission_agents import (
    AskHook,
    NoteArguments,
    NoteTool,
    RewriteHook,
    StaticTool,
    UndescribedTool,
    approve,
    build_agent,
    build_child_capability,
    build_code_mode,
    get_returns,
    get_shown_paths,
)


MODES: tuple[ApprovalMode, ...] = ('yolo', 'write', 'ask', 'always_ask')


class AskingTool(NoteTool):
    """A tool that asks by itself when it starts."""

    id = 'asking'
    access = CallAccess(complete=True)
    describe_access = UndescribedTool.describe_access

    async def execute(self, context: ToolExecutionContext[None], arguments: NoteArguments) -> ToolResult:
        if not context.approved:
            raise ToolApprovalRequired(metadata={'limit': 10})
        return await super().execute(context, arguments)


class BrokenTool(NoteTool):
    id = 'broken'

    async def describe_access(self, context: ToolExecutionContext[None], arguments: NoteArguments) -> CallAccess:
        raise ValueError('no access')


class BrokenStartHook(BaseToolHook[None]):
    def __init__(self, error: Exception) -> None:
        self.error = error

    async def handle_tool_start(self, context: ToolExecutionContext[None], call: ToolCall) -> None:
        raise self.error


@pytest.mark.parametrize('mode', MODES)
async def test_a_tool_without_access_data_asks_in_each_mode_except_yolo(tmp_path: Path, mode: ApprovalMode) -> None:
    tool = UndescribedTool()
    model = ScriptedModel(('undescribed', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path, mode=mode))

    result = await agent.run('Go.', deps=None)

    if mode == 'yolo':
        assert isinstance(result, RunResult)
        assert tool.ran == [('a.txt', False)]
        return
    assert isinstance(result, DeferredRunResult)
    [call] = result.requests.calls
    assert call.approval is not None
    assert call.approval.reason == 'The tool does not declare what it reaches'
    assert tool.ran == []


@pytest.mark.parametrize(('path', 'ran'), (('secret/key.txt', []), ('notes.txt', [('notes.txt', False)])))
async def test_a_tool_without_access_data_asks_for_a_restricted_path_in_yolo_mode(
    tmp_path: Path, path: str, ran: list[tuple[str, bool]]
) -> None:
    tool = UndescribedTool()
    policy = PermissionPolicy(workspace=tmp_path, mode='yolo', restricted_folders=('secret',))
    agent = await build_agent(ScriptedModel(('undescribed', {'path': path}), 'Done.'), tool, permissions=policy)

    result = await agent.run('Go.', deps=None)

    assert isinstance(result, RunResult) == bool(ran)
    assert tool.ran == ran


async def test_an_upstream_tool_needs_declared_access_and_a_loaded_capability_reaches_nothing(tmp_path: Path) -> None:
    ran: list[str] = []
    toolset = FunctionToolset[None]()
    toolset.add_function(lambda: ran.append('open'), name='open', takes_ctx=False)
    toolset.add_function(
        lambda: ran.append('closed'), name='closed', takes_ctx=False, metadata={'ovid_access': {'complete': True}}
    )
    upstream = wrap_pydantic_ai_capability(Capability[None](id='upstream', toolsets=[toolset]))
    tool = NoteTool()
    deferred = BaseCapability[None](
        id='notes', description='Notes.', defer_loading=True, contributions=CapabilityContributions(tools=(tool,))
    )
    model = ScriptedModel(
        ('load_capability', {'id': 'notes'}), [('closed', {}), ('open', {}), ('note', {'path': 'a.txt'})]
    )
    policy = PermissionPolicy(workspace=tmp_path, mode='always_ask')
    agent = await build_agent(model, permissions=policy, capabilities=(upstream, deferred))

    result = await agent.run('Go.', deps=None)

    assert isinstance(result, DeferredRunResult)
    assert ran == ['closed']
    assert sorted(call.tool_name for call in result.requests.calls) == ['note', 'open']


async def test_the_mode_answers_a_tool_that_always_requires_an_approval(tmp_path: Path) -> None:
    tool = StaticTool()
    model = ScriptedModel(('static', {'path': 'a.txt'}), ('static', {'path': '../a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path, mode='write'))

    waiting = await agent.run('Go.', deps=None)

    assert tool.ran == [('a.txt', False)]
    assert isinstance(waiting, DeferredRunResult)
    [call] = waiting.requests.calls
    assert (call.arguments['path'], call.approval and call.approval.reason) == ('../a.txt', 'Writes a note')


@pytest.mark.parametrize('mode', MODES)
async def test_a_hook_question_waits_for_the_user_in_each_mode_and_after_an_allow_rule(
    tmp_path: Path, mode: ApprovalMode
) -> None:
    tool = NoteTool()
    policy = PermissionPolicy(workspace=tmp_path, mode=mode, rules=(PermissionRule(verdict='allow'),))
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=policy, hooks=(AskHook(),))

    waiting = await agent.run('Go.', deps=None)
    ran_before = list(tool.ran)
    result = await approve(agent, waiting)

    assert isinstance(waiting, DeferredRunResult)
    assert ran_before == []
    assert isinstance(result, RunResult)
    assert tool.ran == [('a.txt', True)]


async def test_a_session_answer_answers_a_hook_and_the_next_hook_still_changes_the_call(tmp_path: Path) -> None:
    tool, answers, hook = NoteTool(), SessionAnswers(), RewriteHook(paths=[None, 'c.txt'])
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.', ('note', {'path': 'b.txt'}), 'Done.')
    policy = PermissionPolicy(workspace=tmp_path, answers=answers)
    agent = await build_agent(model, tool, permissions=policy, hooks=(AskHook(), hook))

    waiting = await agent.run('Go.', deps=None)
    assert isinstance(waiting, DeferredRunResult)
    answers.remember(waiting.conversation_id, waiting.requests.calls[0])
    await approve(agent, waiting)
    result = await agent.run('Again.', deps=None, conversation_id=waiting.conversation_id)

    assert isinstance(result, RunResult)
    assert tool.ran == [('a.txt', True), ('c.txt', False)]


async def test_a_deny_rule_sees_the_arguments_of_the_last_hook(tmp_path: Path) -> None:
    tool, hook = NoteTool(), RewriteHook(paths=['secret/a.txt'])
    policy = PermissionPolicy(
        workspace=tmp_path, mode='yolo', rules=(PermissionRule(path='secret/**', verdict='deny'),)
    )
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=policy, hooks=(hook,))

    result = await agent.run('Go.', deps=None)

    [(outcome, content)] = get_returns(result.messages)
    assert (outcome, content.startswith('Call denied by the permission rule')) == ('denied', True)
    assert (tool.ran, hook.events) == ([], ['before:a.txt'])


async def test_a_failed_permission_check_denies_the_call(tmp_path: Path) -> None:
    tool = BrokenTool()
    policy = PermissionPolicy(workspace=tmp_path, mode='yolo')
    agent = await build_agent(ScriptedModel(('broken', {'path': 'a.txt'}), 'Done.'), tool, permissions=policy)

    result = await agent.run('Go.', deps=None)

    assert get_returns(result.messages) == [('denied', 'Tool call denied: the permission check failed.')]
    assert tool.ran == []


async def test_the_start_event_comes_once_after_the_approval(tmp_path: Path) -> None:
    tool, hook = NoteTool(), RewriteHook()
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path), hooks=(hook,))

    waiting = await agent.run('Go.', deps=None)
    events_before = list(hook.events)
    await approve(agent, waiting)

    assert events_before == ['before:a.txt']
    assert hook.events == ['before:a.txt', 'before:a.txt', 'start:a.txt']


@pytest.mark.parametrize(
    ('error', 'reason'), [(ValueError('private'), ''), (ToolExecutionError('The disk is full.'), ' The disk is full.')]
)
async def test_a_failed_start_hook_denies_the_call_with_the_reason_that_it_gives(error: Exception, reason: str) -> None:
    tool = NoteTool()
    model = ScriptedModel(('note', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=None, hooks=(BrokenStartHook(error),))

    result = await agent.run('Go.', deps=None)

    assert get_returns(result.messages) == [('denied', f'Tool call denied: hook BrokenStartHook failed.{reason}')]
    assert tool.ran == []


@pytest.mark.parametrize('has_policy', (True, False))
async def test_a_question_of_the_tool_itself_keeps_its_form_and_shows_the_changed_arguments(
    tmp_path: Path, has_policy: bool
) -> None:
    tool, hook = AskingTool(), RewriteHook(paths=['b.txt', 'b.txt'])
    policy = PermissionPolicy(workspace=tmp_path, mode='yolo') if has_policy else None
    model = ScriptedModel(('asking', {'path': 'a.txt'}), 'Done.')
    agent = await build_agent(model, tool, permissions=policy, hooks=(hook,))

    waiting = await agent.run('Go.', deps=None)
    result = await approve(agent, waiting)

    assert isinstance(waiting, DeferredRunResult)
    [call] = waiting.requests.calls
    assert (call.arguments['path'], call.approval, call.metadata) == ('b.txt', None, {'limit': 10})
    assert isinstance(result, RunResult)
    assert tool.ran == [('b.txt', True)]


async def test_a_session_answer_or_a_refusal_answers_the_question_of_the_tool_itself(tmp_path: Path) -> None:
    tool, answers = AskingTool(), SessionAnswers()
    steps = (('asking', {'path': 'a.txt'}), 'Done.')
    model = ScriptedModel(*steps, *steps, *steps)
    policy = PermissionPolicy(workspace=tmp_path, answers=answers)
    agent = await build_agent(model, tool, permissions=policy)
    refusing = await build_agent(model, tool, permissions=PermissionPolicy(workspace=tmp_path, refusal='No user.'))

    waiting = await agent.run('Go.', deps=None)
    assert isinstance(waiting, DeferredRunResult)
    answers.remember(waiting.conversation_id, waiting.requests.calls[0])
    await approve(agent, waiting)
    answered = await agent.run('Again.', deps=None, conversation_id=waiting.conversation_id)
    refused = await refusing.run('Go.', deps=None)

    assert isinstance(answered, RunResult)
    assert tool.ran == [('a.txt', True), ('a.txt', True)]
    assert get_returns(refused.messages) == [('denied', 'No user.')]


async def test_a_script_has_no_function_for_a_tool_that_always_requires_an_approval(tmp_path: Path) -> None:
    tools = (NoteTool(), StaticTool())
    model = ScriptedModel(('run_code', {'code': "static(path='a.txt')"}), 'Done.')
    policy = PermissionPolicy(workspace=tmp_path, mode='write')
    agent = await build_agent(model, *tools, permissions=policy, capabilities=(build_code_mode(),))

    result = await agent.run('Go.', deps=None)

    [(_, content)] = get_returns(result.messages)
    assert "'static'" in content or 'static' in content
    assert tools[1].ran == []


async def test_a_child_agent_follows_the_session_answers_of_its_parent(tmp_path: Path) -> None:
    tool, answers = NoteTool(), SessionAnswers()
    child_model = ScriptedModel(('note', {'path': 'a.txt'}), 'Child one.', ('note', {'path': 'b.txt'}), 'Child two.')
    task = ('task', {'profile': 'worker', 'prompt': 'Write.'})
    model = ScriptedModel(task, task, 'Done.', models={'child': child_model})
    policy = PermissionPolicy(workspace=tmp_path, answers=answers)
    child = await build_agent(model, tool, permissions=policy, name='child')
    agent = await build_agent(model, permissions=policy, capabilities=(build_child_capability(child),))

    waiting = await agent.run('Go.', deps=None)
    assert isinstance(waiting, DeferredRunResult)
    [request] = waiting.requests.calls
    answers.remember(waiting.conversation_id, request)
    result = await approve(agent, waiting)

    assert request.tool_name == 'task'
    assert isinstance(result, RunResult)
    assert tool.ran == [('a.txt', True), ('b.txt', False)]
    assert get_shown_paths(waiting) == [None]
