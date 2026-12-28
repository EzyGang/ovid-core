from ovid_core.messages.content import BinaryContent, TextContent
from ovid_core.messages.models import AgentMessage, ToolCallPart, ToolReturnPart, UserPromptPart
from ovid_core.persistence import ConversationHistoryStore, ConversationStore
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.testing.stores._samples import NOW, build_prompt, build_reply
from ovid_core.testing.stores._suite import StoreSuite, expect, require_protocol


class HistoryCases(StoreSuite[ConversationStore]):
    async def test_an_unknown_conversation_is_empty(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()

            expect(await store.load(conversation_id), (), 'An unknown conversation loads as an empty history.')
            await store.append(conversation_id, ())
            expect(await store.load(conversation_id), (), 'An empty append changes nothing.')

    async def test_messages_keep_their_order_and_content(self) -> None:
        async with self._use_store() as store:
            conversation_id = ConversationId.new()
            first, second = _build_exchange(conversation_id), (build_prompt(conversation_id, 'two'),)

            await store.append(conversation_id, first)
            before = await store.load(conversation_id)
            await store.append(conversation_id, second)

            expect(before, first, 'load returns each message with the content that append got.')
            expect(await store.load(conversation_id), (*first, *second), 'append adds the messages in order.')

    async def test_two_conversations_stay_apart(self) -> None:
        async with self._use_store() as store:
            one, two = ConversationId.new(), ConversationId.new()

            await store.append(one, (build_prompt(one, 'one'),))
            await store.append(two, (build_prompt(two, 'two'),))
            await store.append(one, (build_reply(one, 'a'),))

            history = (build_prompt(one, 'one'), build_reply(one, 'a'))
            expect(await store.load(one), history, 'A conversation holds only its own messages.')
            expect(await store.load(two), (build_prompt(two, 'two'),), 'A conversation holds only its own messages.')

    async def test_messages_survive_a_restart(self) -> None:
        self._require_durable()
        conversation_id = ConversationId.new()
        messages = _build_exchange(conversation_id)
        async with self._use_store() as store:
            await store.append(conversation_id, messages)

        async with self._use_store() as store:
            expect(await store.load(conversation_id), messages, 'The messages are durable when append returns.')

    async def test_commit_replaces_the_history_when_it_differs(self) -> None:
        async with self._use_store() as opened:
            store = _require_history(opened)
            conversation_id = ConversationId.new()
            one, two, three = (build_prompt(conversation_id, text) for text in ('one', 'two', 'three'))
            summary = build_prompt(conversation_id, 'summary')

            await store.commit(conversation_id, (one,), (one,))
            expect(await store.load(conversation_id), (one,), 'commit stores the messages of a run.')
            await store.commit(conversation_id, (two,), (summary, two))
            expect(await store.load(conversation_id), (summary, two), 'load returns the history of the last commit.')
            await store.append(conversation_id, (three,))
            expect(await store.load(conversation_id), (summary, two, three), 'append adds to the committed history.')
            await store.commit(conversation_id, (), (summary,))
            expect(await store.load(conversation_id), (summary,), 'commit replaces the history without a message.')

    async def test_a_committed_history_survives_a_restart(self) -> None:
        self._require_durable()
        conversation_id = ConversationId.new()
        summary, prompt = build_prompt(conversation_id, 'summary'), build_prompt(conversation_id, 'one')
        async with self._use_store() as opened:
            await _require_history(opened).commit(conversation_id, (prompt,), (summary,))

        async with self._use_store() as opened:
            expect(await opened.load(conversation_id), (summary,), 'The history is durable when commit returns.')


def _require_history(store: ConversationStore) -> ConversationHistoryStore:
    return require_protocol(
        store, ConversationHistoryStore, missing='a run after a compaction loads the full transcript again.'
    )


def _build_exchange(conversation_id: ConversationId) -> tuple[AgentMessage, ...]:
    image = BinaryContent(data='eA==', media_type='image/png')
    prompt = UserPromptPart(content=(TextContent(content='Look at “this” ✓\n'), image))
    result = ToolReturnPart(
        tool_name='read', content={'lines': [1, None]}, tool_call_id='call-1', metadata={'path': 'a.py'}
    )

    return (
        AgentMessage(role='request', parts=(prompt,), conversation_id=conversation_id, timestamp=NOW),
        build_reply(conversation_id, ToolCallPart(tool_name='read', arguments={'path': 'a.py'}, tool_call_id='call-1')),
        AgentMessage(role='request', parts=(result,), conversation_id=conversation_id, timestamp=NOW),
        build_reply(conversation_id, 'Done.'),
    )
