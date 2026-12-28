from datetime import UTC, datetime

import pytest

from ovid_core import AgentDefinition, AgentFactory, InMemoryConversationStore
from ovid_core.config import ModelConfig, OvidConfig
from ovid_core.errors import AgentRunError
from ovid_core.messages import (
    AgentMessage,
    AppEntryPart,
    CompactionPart,
    MessagePart,
    RetryPromptPart,
    TextPart,
    ToolReturnPart,
    UserPromptPart,
)
from ovid_core.persistence import ContextEntry, ConversationTree, build_linear_tree, get_turns
from ovid_core.routing import ModelRef
from ovid_core.runtime import ConversationId, EntryId, RunId
from ovid_core.server import AgentRegistration, AgentRunRequest
from ovid_core.testing import ScriptedModel
from ovid_core.tools import DeferredToolAnswer, ToolCallApproved, ToolCallDenied, ToolCallReturned
from tests.server.server_helpers import build_dependencies
from tests.server.tree_helpers import CONTEXT, build_prompt_request, build_tree_runtime, run
from tests.support.agent_consumer import AgentDependencies, ConsumerToolset
from tests.support.deferred_consumer import DangerTool, QuestionTool
from tests.support.helpers import make_request_usage


async def build_writer(model: ScriptedModel) -> AgentRegistration[AgentDependencies, str]:
    factory = AgentFactory(
        config=OvidConfig(models={'primary': ModelConfig(provider='test', model='test')}), model_factory=model
    )
    definition = AgentDefinition[AgentDependencies, str](
        model=ModelRef(name='primary'),
        deps_type=AgentDependencies,
        output_type=str,
        toolsets=(ConsumerToolset((DangerTool(), QuestionTool())),),
    )
    return AgentRegistration(
        id='writer', description='Write.', agent=await factory.build(definition), dependencies=build_dependencies
    )


async def test_answers_and_a_resume_continue_a_turn_and_a_report_starts_one() -> None:
    model = ScriptedModel(
        ('danger', {'value': 1}, 'c1'),
        ('ask', {'value': 2}, 'c2'),
        ('danger', {'value': 3}, 'c3'),
        'Changed.',
        ('danger', {'value': 4}, 'c4'),
    )
    store, conversation_id = InMemoryConversationStore(), ConversationId.new()
    runtime = build_tree_runtime(await build_writer(model), store)

    async def answer(call_id: str, value: DeferredToolAnswer) -> None:
        await run(runtime, AgentRunRequest(answers={call_id: value}, conversation_id=conversation_id))

    await run(runtime, build_prompt_request('Change.', conversation_id))
    await answer('c1', ToolCallApproved())
    await answer('c2', ToolCallReturned(value='Yes.'))
    await answer('c3', ToolCallDenied())
    await runtime.runs.follow_up_conversation(conversation_id, 'The build ended.')
    await run(runtime, AgentRunRequest(continue_pending=True, conversation_id=conversation_id))
    waiting = await store.load(conversation_id)
    with pytest.raises(AgentRunError):
        await run(runtime, build_prompt_request('Next.', conversation_id))
    resumed = build_tree_runtime(await build_writer(ScriptedModel('Resumed.')), store)
    await run(resumed, AgentRunRequest(resume=True, conversation_id=conversation_id))

    turns = get_turns(await store.load_tree(conversation_id))
    listing = await resumed.trees.get_tree('writer', conversation_id, CONTEXT)
    await store.move_leaf(conversation_id, turns[2].parent_id)
    runs = [journaled.run_id for journaled in (await store.load_journal(conversation_id)).runs]
    requests = await store.load_deferred_requests(conversation_id)

    assert [(turn.prompt, turn.run_ids) for turn in turns] == [
        ('Change.', tuple(runs[:4])),
        ('The build ended.', (runs[4],)),
        ('Next.', tuple(runs[5:])),
    ]
    assert turns[0].parent_id is None
    assert await store.load(conversation_id) == waiting
    assert requests is not None and [call.tool_call_id for call in requests.calls] == ['c4']
    assert [entry.preview for entry in listing.entries if entry.kind == 'context'] == ['Context changed']


def build_request(*parts: MessagePart, run_id: RunId | None = None) -> AgentMessage:
    return AgentMessage(role='request', parts=parts, run_id=run_id)


def build_result(outcome: str) -> ToolReturnPart:
    return ToolReturnPart.model_validate(
        {'tool_name': 'edit', 'content': 'ok', 'tool_call_id': 'c1', 'outcome': outcome}
    )


def test_a_prompt_with_answers_continues_the_turn_and_the_leading_requests_belong_to_the_new_one() -> None:
    first, answered, retried, merged, last = (RunId.new() for _ in range(5))
    reply = AgentMessage(role='response', parts=(TextPart(content='a'),), request_usage=make_request_usage())
    queued = UserPromptPart(content='Queued.')
    messages = (
        reply,
        build_request(UserPromptPart(content='One.')),
        build_request(UserPromptPart(content='Two.')),
        build_request(UserPromptPart(content='Three.'), run_id=first),
        build_request(queued, run_id=first),
        build_request(build_result('success'), queued, run_id=answered),
        build_request(RetryPromptPart(content='Again.', tool_call_id='c1'), queued, run_id=retried),
        build_request(build_result('interrupted'), UserPromptPart(content='Four.'), run_id=merged),
        build_request(build_result('interrupted')),
        build_request(AppEntryPart(entry_type='bookmark'), run_id=last),
        build_request(queued, UserPromptPart(content='Five.'), run_id=last),
    )
    tree = build_linear_tree(ConversationId.new(), messages)

    turns = get_turns(tree)

    ids = [None, *(entry.id for entry in tree.entries)]
    assert [(turn.prompt, turn.run_ids, ids.index(turn.parent_id)) for turn in turns] == [
        (None, (), 0),
        ('One.', (), 1),
        ('Two.', (), 2),
        ('Three.', (first, answered, retried), 3),
        ('Four.', (merged,), 7),
        ('Queued.\nFive.', (last,), 8),
    ]


def test_only_a_context_entry_with_a_new_summary_is_a_compaction() -> None:
    summary, prompt = build_request(CompactionPart(content='Old work.')), build_request(UserPromptPart(content='One.'))
    contexts: list[ContextEntry] = []
    for history in ((prompt,), (summary,), (summary, prompt), (build_request(CompactionPart(content='New work.')),)):
        parent_id = contexts[-1].id if contexts else None
        contexts.append(
            ContextEntry(id=EntryId.new(), parent_id=parent_id, created_at=datetime.now(UTC), history=history)
        )
    tree = ConversationTree(
        conversation_id=ConversationId.new(), leaf_id=contexts[-1].id, entries=tuple(contexts), origin=None
    )

    assert [tree.is_compaction(entry) for entry in contexts] == [False, True, False, True]
    assert get_turns(tree) == ()
