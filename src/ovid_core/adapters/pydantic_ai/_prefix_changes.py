import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import blake2b
from itertools import takewhile, zip_longest

from pydantic import JsonValue
from pydantic_ai import RunContext as PydanticRunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse
from pydantic_ai.models import ModelRequestContext
from pydantic_core import to_jsonable_python

from ovid_core.adapters.pydantic_ai._events import OvidPromptPrefixChanged, PromptPrefixPiece


@dataclass(frozen=True, slots=True)
class _Piece:
    kind: PromptPrefixPiece
    digest: bytes
    message_index: int | None = None
    role: str | None = None


@dataclass
class PromptPrefixChangesCapability[Deps](AbstractCapability[Deps]):
    """Emit `ovid.prompt_prefix_changed` when a request does not extend the previous request of its conversation and
    model.

    The pieces come from the Pydantic AI request after the `before_model_request` hooks, not from the wire bytes. A
    message piece keeps only the kind and the parts without timestamps, because a history that Ovid stores and loads
    again keeps no response metadata and gets new part timestamps.
    """

    _previous: dict[tuple[str | None, str], tuple[_Piece, ...]] = field(default_factory=dict, init=False, repr=False)

    async def after_model_request(
        self,
        ctx: PydanticRunContext[Deps],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        model_name = request_context.model.model_name
        pieces = _cut_pieces(request_context)
        key = (ctx.conversation_id, model_name)
        previous = self._previous.get(key, ())
        self._previous[key] = pieces
        changed = next(
            (new or old for old, new in zip_longest(previous, pieces) if old is not None and old != new),
            None,
        )
        if changed is not None:
            usage = response.usage
            await ctx.emit(
                OvidPromptPrefixChanged(
                    step=ctx.run_step,
                    piece=changed.kind,
                    message_index=changed.message_index,
                    role=changed.role,
                    input_tokens=usage.input_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                )
            )

        return response


def _cut_pieces(request_context: ModelRequestContext) -> tuple[_Piece, ...]:
    model = request_context.model
    # Each model class decides which deferred tools reach the provider, and how. Upstream exposes that decision only
    # through this private method.
    parameters = model._tools_resolved_for_messages(request_context.model_request_parameters)
    # A native tool can hold a local search function, which never reaches the provider.
    tools = sorted(
        json.dumps(to_jsonable_python(value, bytes_mode='base64', fallback=lambda _: None), sort_keys=True)
        for value in (
            *((tool, parameters.visibility_of(tool.name)) for tool in parameters.declared_function_tools),
            *parameters.native_tools,
        )
    )
    messages = ModelMessagesTypeAdapter.dump_python(
        request_context.messages,
        mode='json',
        include={'__all__': {'kind', 'parts'}},
        exclude={'__all__': {'parts': {'__all__': {'timestamp'}}}},
    )
    # Every adapter lifts the leading system prompts of the first message into the provider's system field, ahead of
    # the instructions. Pydantic AI adds its framing announcement there once a history needs it.
    parts = messages[0]['parts']
    standing = list(takewhile(lambda part: part['part_kind'] == 'system-prompt', parts))
    messages[0]['parts'] = parts[len(standing) :]
    instructions = [part['content'] for part in standing] + [
        part.content for part in parameters.instruction_parts or ()
    ]

    return (
        _Piece('model', _digest(model.model_name)),
        _Piece('tools', _digest(tools)),
        _Piece('instructions', _digest(instructions)),
        *(_Piece('message', _digest(message), index, message['kind']) for index, message in enumerate(messages)),
    )


def _digest(value: str | Sequence[str] | Mapping[str, JsonValue]) -> bytes:
    return blake2b(json.dumps(value, sort_keys=True).encode(), digest_size=16).digest()
