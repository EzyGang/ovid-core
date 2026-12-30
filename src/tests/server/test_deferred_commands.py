from pydantic import JsonValue

from ovid_core import InMemoryConversationStore
from ovid_core.runtime import ConversationId
from ovid_core.server import StdioAgentServer, allow_parent_process, build_deferred_commands, create_stdio_server
from ovid_core.testing import open_stdio_client
from ovid_core.tools import ToolCallApproved, ToolCallFailed
from tests.support.deferred_consumer import DangerTool, ExternalTool, ScriptedModel, build_deferred_registration


_CONVERSATION_ID = ConversationId.new()
_ARGUMENTS: JsonValue = {'conversation_id': str(_CONVERSATION_ID)}


async def test_a_restarted_server_lists_the_open_calls_that_the_client_then_answers() -> None:
    model = ScriptedModel(('danger', {'value': 1}, 'c1'), ('external', {'value': 2}, 'e1'))
    danger, store = DangerTool(), InMemoryConversationStore()
    registration = await build_deferred_registration(model, (danger, ExternalTool()))

    def create_server() -> StdioAgentServer:
        commands = build_deferred_commands(store)
        return create_stdio_server(
            agents=(registration,), authorize=allow_parent_process, commands=commands, store=store
        )

    async with open_stdio_client(create_server().run) as client:
        empty = await client.run_command('deferred-calls-list', _ARGUMENTS)
        paused = await client.run('writer', 'Delete.', conversation_id=_CONVERSATION_ID)
    async with open_stdio_client(create_server().run) as client:
        listed = await client.run_command('deferred-calls-list', _ARGUMENTS)
        answers = {'c1': ToolCallApproved(), 'e1': ToolCallFailed(message='down')}
        await client.run('writer', answers=answers, conversation_id=_CONVERSATION_ID)
        answered = await client.run_command('deferred-calls-list', _ARGUMENTS)

    assert empty == answered == {'requests': None}
    assert paused.requests is not None
    assert listed == {'requests': paused.requests.model_dump(mode='json')}
    assert danger.calls == [(1, True)]
