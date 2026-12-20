from datetime import UTC, datetime

from ovid_core.compaction import ContextPruningCapability, InMemoryPrunedResultStore
from ovid_core.messages import AgentMessage, AppEntryPart, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRegistration, AgentRunRequest, AuthorizationResult, RequestContext
from ovid_core.usage import RequestUsage
from tests.support.agent_helpers import create_agent_factory
from tests.support.journal_consumer import TranscriptStore, build_run_request
from tests.support.partial_consumer import open_stdio_session
from tests.support.pruning_consumer import TEXT, build_definition, build_reader_model


ENTRY = AppEntryPart(entry_type='bookmark', data={'line': 3})
LARGE = TEXT * 5


def _build_prior_messages(conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
    now = datetime.now(UTC)
    call = ToolCallPart(tool_name='read', arguments={'path': 'mem://b0.py'}, tool_call_id='p0')
    metadata = {'url': 'mem://b0.py', 'scheme': 'mem', 'offset': 1, 'next_offset': None, 'truncated': False}
    result = ToolReturnPart(tool_name='read', content=LARGE, tool_call_id='p0', metadata=metadata)
    usage = RequestUsage(model_name='reader')
    return tuple(
        message.model_copy(update={'conversation_id': conversation_id})
        for message in (
            AgentMessage(role='request', parts=(UserPromptPart(content='Start.'),)),
            AgentMessage(role='request', parts=(ENTRY,)),
            AgentMessage(role='response', parts=(call,), request_usage=usage, timestamp=now, model_name='reader'),
            AgentMessage(role='request', parts=(result,)),
            AgentMessage(
                role='response',
                parts=(TextPart(content='ok'),),
                request_usage=usage,
                timestamp=now,
                model_name='reader',
            ),
        )
    )


async def _build_dependencies(context: RequestContext, authorization: AuthorizationResult) -> None:
    del context, authorization


def _get_results(messages: tuple[AgentMessage, ...]) -> list[tuple[str, bool]]:
    return [
        (part.tool_call_id, isinstance(part.metadata, dict) and 'ovid_pruned' in part.metadata)
        for message in messages
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


async def test_a_pressure_batch_inside_a_run_stores_each_original_once_and_keeps_the_app_entries_in_place() -> None:
    conversation_id = ConversationId.new()
    store = TranscriptStore()
    prior = _build_prior_messages(conversation_id)
    await store.commit(conversation_id, prior, prior)
    capability = ContextPruningCapability[None](id='pruning', originals=InMemoryPrunedResultStore())
    paths = ['mem://b0.py', 'mem://b1.py', 'mem://b2.py', 'mem://b3.py']
    model = build_reader_model(paths, context_window=20_000)
    agent = await create_agent_factory({'primary': model}).build(build_definition(capability, text=LARGE))
    registration = AgentRegistration(
        id='writer', description='Read files.', agent=agent, dependencies=_build_dependencies
    )
    request = AgentRunRequest(prompt='Go.', conversation_id=conversation_id)

    frames = await open_stdio_session(registration, store, build_run_request('r1', request), 'r1')  # ty: ignore[invalid-argument-type]
    history = await store.load(conversation_id)
    applied = [
        event['payload']
        for frame in frames
        if isinstance(event := frame.get('event'), dict) and event.get('event') == 'context_pruning.applied'
    ]

    assert [(payload['gate'], payload['aged']) for payload in applied] == [('pressure', 2)]  # ty: ignore[not-subscriptable]
    assert _get_results(store.transcript) == [('p0', False), ('c2', False), ('c3', False), ('c4', False)]
    assert _get_results(history) == [('p0', True), ('c2', True), ('c3', False), ('c4', False)]
    assert history[1].parts == (ENTRY,)
    assert history[:3] == prior[:3]
