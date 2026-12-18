import pytest
from pydantic import ValidationError
from pytest_mock import MockerFixture

from ovid_core.errors import RunNotActiveError
from ovid_core.messages.content import ImageUrl, TextContent
from ovid_core.runtime import ConversationId
from ovid_core.server import AgentRunRequest
from ovid_core.server.active_runs import _ActiveRuns
from ovid_core.server.errors import _NothingPendingError
from ovid_core.server.pending import _build_continued_prompt, _PendingQueues


async def test_follow_up_of_a_conversation_queues_while_the_run_ends_and_drops_a_full_queue(
    mocker: MockerFixture,
) -> None:
    runs, conversation_id = _ActiveRuns(), ConversationId.new()
    async with runs.run('writer') as active:
        runs.admit(active, conversation_id)
        active.stream = mocker.Mock()
        active.stream.follow_up.side_effect = RunNotActiveError('Run is not active')
        deliveries = [await runs.follow_up_conversation(conversation_id, f'Report {index}.') for index in range(33)]

    assert deliveries == ['queued'] * 32 + ['dropped']


def test_continue_pending_takes_text_and_files_and_excludes_other_input() -> None:
    image = ImageUrl(url='https://example.com/a.png')
    conversation_id = ConversationId.new()

    assert _build_continued_prompt(('One.', 'Two.')) == 'One.\n\nTwo.'
    assert _build_continued_prompt(('One.', (image,))) == (TextContent(content='One.'), image)
    with pytest.raises(ValidationError, match='cannot carry a prompt, tool answers, or resume'):
        AgentRunRequest(continue_pending=True, prompt='Go.', conversation_id=conversation_id)
    with pytest.raises(ValidationError, match='continue_pending require a conversation ID'):
        AgentRunRequest(continue_pending=True)


def test_continue_pending_sends_only_reports_and_the_next_prompt_run_gets_the_steer_content() -> None:
    queues, conversation_id = _PendingQueues(), ConversationId.new()
    queues.add(conversation_id, 'Steer.')
    queues.add_report(conversation_id, 'Report.')
    queues.add(conversation_id, 'Later.')

    assert queues.pop_reports(conversation_id) == ('Report.',)
    pending = queues.get_content(conversation_id)
    assert pending.items == ('Steer.', 'Later.')
    pending.sent = True
    queues.forget_sent(conversation_id, pending)
    assert queues.get_content(conversation_id).items == ()


def test_continue_pending_with_only_steer_content_has_nothing_pending() -> None:
    queues, conversation_id = _PendingQueues(), ConversationId.new()
    queues.add_report(conversation_id, 'Report.')
    assert queues.pop_reports(conversation_id) == ('Report.',)
    queues.add(conversation_id, 'Steer.')

    with pytest.raises(_NothingPendingError):
        queues.pop_reports(conversation_id)
    assert queues.get_content(conversation_id).items == ('Steer.',)
