import asyncio
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Concatenate, Self

from pydantic import JsonValue, model_validator

from ovid_core.models import BaseModel
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.server.contracts import AuthorizationResult, CommandRegistration, RequestContext


type CommandCallback[Result: BaseModel] = Callable[
    [RequestContext, AuthorizationResult, JsonValue],
    Awaitable[Result],
]


class ConversationArguments(BaseModel):
    conversation_id: ConversationId


class CancelArguments[Id](ConversationArguments):
    id: Id | None = None
    all: bool = False

    @model_validator(mode='after')
    def validate_one_target(self) -> Self:
        if (self.id is None) != self.all:
            raise ValueError('a cancel command takes either id or all: true')
        return self


def wrap_contextless_command[Result: BaseModel, **P](
    callback: Callable[P, Awaitable[Result]],
) -> Callable[
    Concatenate[RequestContext, AuthorizationResult, JsonValue, P],
    Awaitable[Result],
]:
    @wraps(callback)
    async def call_without_context(
        _context: RequestContext,
        _authorization: AuthorizationResult,
        _arguments: JsonValue,
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> Result:
        return await callback(*args, **kwargs)

    return call_without_context


def validate_command_arguments[Arguments: BaseModel, Result: BaseModel, **P](
    arguments_type: type[Arguments],
) -> Callable[
    [
        Callable[
            Concatenate[RequestContext, AuthorizationResult, Arguments, P],
            Awaitable[Result],
        ],
    ],
    Callable[
        Concatenate[RequestContext, AuthorizationResult, JsonValue, P],
        Awaitable[Result],
    ],
]:
    def decorate_command(
        callback: Callable[
            Concatenate[RequestContext, AuthorizationResult, Arguments, P],
            Awaitable[Result],
        ],
    ) -> Callable[
        Concatenate[RequestContext, AuthorizationResult, JsonValue, P],
        Awaitable[Result],
    ]:
        @wraps(callback)
        async def call_validated(
            context: RequestContext,
            authorization: AuthorizationResult,
            arguments: JsonValue,
            /,
            *args: P.args,
            **kwargs: P.kwargs,
        ) -> Result:
            request = arguments_type.model_validate(arguments)

            return await callback(context, authorization, request, *args, **kwargs)

        return call_validated

    return decorate_command


def build_command_handler[Arguments: BaseModel, Result: BaseModel](
    arguments_type: type[Arguments],
    operation: Callable[[Arguments], Awaitable[Result]],
) -> CommandCallback[Result]:
    """Build the handler of an operation that needs only the validated arguments."""

    @validate_command_arguments(arguments_type)
    async def handle_command(
        _context: RequestContext, _authorization: AuthorizationResult, arguments: Arguments, /
    ) -> Result:
        return await operation(arguments)

    return handle_command


class _CommandHandler[Result: BaseModel]:
    def __init__(self, callback: CommandCallback[Result], timeout_seconds: float | None) -> None:
        self._callback = callback
        self._timeout_seconds = timeout_seconds

    async def __call__(
        self,
        context: RequestContext,
        authorization: AuthorizationResult,
        arguments: JsonValue,
        /,
    ) -> JsonValue:
        async with asyncio.timeout(self._timeout_seconds):
            result = await self._callback(context, authorization, arguments)

        return result.model_dump(mode='json')


def register_command[Result: BaseModel](
    *,
    command_id: str,
    description: str,
    handler: CommandCallback[Result],
    timeout_seconds: float | None = 300,
    concurrent: bool = False,
    request_timeout: bool = True,
) -> CommandRegistration:
    """Register a command that ends with a `timeout` error after `timeout_seconds`.

    `ServerConfig.request_timeout_seconds` also limits each command, and the smaller of the two values ends it.
    With `request_timeout=False`, the limit of the server covers only the authorization of the command.
    A `concurrent` command starts at once, also while a run of the same conversation is active.
    """
    return CommandRegistration(
        id=command_id,
        description=description,
        handler=_CommandHandler(handler, timeout_seconds),
        concurrent=concurrent,
        request_timeout=request_timeout,
    )
