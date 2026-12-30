import asyncio

import pytest
from pydantic import JsonValue

from ovid_core.models import BaseModel
from ovid_core.runtime import ConversationId
from ovid_core.server import (
    AuthorizationCallback,
    AuthorizationResult,
    CancelArguments,
    CommandRegistration,
    RequestContext,
    ServerConfig,
    allow_parent_process,
    build_command_handler,
    create_stdio_server,
    register_command,
    validate_command_arguments,
    wrap_contextless_command,
)
from ovid_core.testing import StdioRequestError, open_stdio_client


CONVERSATION = str(ConversationId.new())


class _Answer(BaseModel):
    text: str


async def _run_command(
    command: CommandRegistration,
    arguments: JsonValue = None,
    *,
    authorize: AuthorizationCallback = allow_parent_process,
    config: ServerConfig = ServerConfig(),
) -> JsonValue:
    server = create_stdio_server(agents=(), commands=(command,), authorize=authorize, config=config)
    async with open_stdio_client(server.run, timeout_seconds=5) as client:
        return await client.run_command(command.id, arguments)


async def test_a_registered_command_ends_at_its_own_deadline() -> None:
    async def wait() -> _Answer:
        await asyncio.Event().wait()
        raise AssertionError('unreachable')

    handler = wrap_contextless_command(wait)
    command = register_command(command_id='wait', description='Wait.', handler=handler, timeout_seconds=0.01)

    with pytest.raises(StdioRequestError, match='timeout: Request timed out'):
        await _run_command(command)


async def test_a_command_with_its_own_limit_runs_longer_than_a_request_but_its_authorization_does_not() -> None:
    async def wait() -> _Answer:
        await asyncio.sleep(0.3)
        return _Answer(text='ended')

    async def authorize_slowly(_context: RequestContext, _resource_id: str, /) -> AuthorizationResult:
        await asyncio.sleep(0.3)
        return AuthorizationResult(allowed=True)

    command = register_command(
        command_id='wait', description='Wait.', handler=wrap_contextless_command(wait), request_timeout=False
    )
    config = ServerConfig(request_timeout_seconds=0.1)

    assert await _run_command(command, config=config) == {'text': 'ended'}
    with pytest.raises(StdioRequestError, match='timeout: Request timed out'):
        await _run_command(command, authorize=authorize_slowly, config=config)


async def test_a_handler_gets_the_context_and_the_validated_arguments() -> None:
    @validate_command_arguments(_Answer)
    async def describe(context: RequestContext, authorization: AuthorizationResult, arguments: _Answer, /) -> _Answer:
        return _Answer(text=f'{authorization.principal} {context.path} {arguments.text}')

    command = register_command(command_id='describe', description='Describe the request.', handler=describe)

    assert await _run_command(command, {'text': 'now'}) == {'text': 'parent-process /commands/describe now'}


@pytest.mark.parametrize(
    ('arguments', 'result'),
    [
        ({'conversation_id': CONVERSATION, 'id': 7}, '7 False'),
        ({'conversation_id': CONVERSATION, 'all': True}, 'None True'),
        ({'conversation_id': CONVERSATION}, None),
        ({'conversation_id': CONVERSATION, 'id': 7, 'all': True}, None),
    ],
)
async def test_a_cancel_command_needs_exactly_one_target(arguments: JsonValue, result: str | None) -> None:
    async def show(request: CancelArguments[int]) -> _Answer:
        return _Answer(text=f'{request.id} {request.all}')

    handler = build_command_handler(CancelArguments[int], show)
    command = register_command(command_id='cancel', description='Cancel.', handler=handler)

    if result is None:
        with pytest.raises(StdioRequestError, match='command_failed: Command execution failed'):
            await _run_command(command, arguments)
    else:
        assert await _run_command(command, arguments) == {'text': result}
