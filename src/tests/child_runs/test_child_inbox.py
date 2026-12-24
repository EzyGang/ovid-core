import asyncio

from pytest_mock import MockerFixture

from ovid_core.child_runs.messages import ParentRelays
from ovid_core.errors import RunNotActiveError
from ovid_core.relay import RelayAddress
from ovid_core.runtime import ConversationId


async def test_a_message_that_meets_an_ended_run_waits_for_the_next_stream(mocker: MockerFixture) -> None:
    relays, parent, child = ParentRelays(), ConversationId.new(), ConversationId.new()
    inbox = relays.open_inbox(parent, child, profile='explore')
    ended, following = mocker.Mock(), mocker.Mock()
    ended.steer.side_effect = RunNotActiveError('Run is not active')
    following.steer.return_value = 'e1'

    with inbox.attach(ended):
        await relays.get_parent_connection(parent).send(RelayAddress(str(child)), 'Use the v2 API.')
        await asyncio.sleep(0)
    ended.steer.assert_called_once()
    with inbox.attach(following):
        await asyncio.sleep(0)

    following.steer.assert_called_once()
    assert await inbox.close() == 1
