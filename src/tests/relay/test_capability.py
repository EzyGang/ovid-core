from typing import cast

import pytest
from pydantic import ValidationError
from pytest_mock import MockerFixture

from ovid_core.relay import (
    InMemoryRelay,
    RelayAddress,
    RelayCapability,
    RelayContactsArguments,
    RelayIdentity,
    RelayMessageId,
    RelayPendingArguments,
    RelaySendArguments,
    RelayToolDescriptions,
    RelayWaitArguments,
)
from ovid_core.tools.base import ToolExecutionContext


async def test_tools_send_read_and_answer_messages_on_the_bound_connection(mocker: MockerFixture) -> None:
    relay = InMemoryRelay()
    alpha = relay.create_connection(RelayIdentity(address=RelayAddress('alpha'), display_name='Alpha'))
    beta = relay.create_connection(RelayIdentity(address=RelayAddress('beta'), display_name='Beta'))
    capability = RelayCapability[None](connection=alpha)
    send, wait, pending, contacts = capability.contributions.tools
    assert capability.id == 'relay'
    assert [tool.id for tool in (send, wait, pending, contacts)] == [
        'relay_send',
        'relay_wait',
        'relay_pending',
        'relay_contacts',
    ]
    context = cast(ToolExecutionContext[None], mocker.Mock())
    question = RelayMessageId.new()

    sent = await send.execute(context, RelaySendArguments(to=RelayAddress('beta'), message='hello', reply_to=question))
    (received,) = await beta.read_pending()
    assert (received.id, received.sender, received.content, received.reply_to) == (
        sent.receipt.message_id,
        RelayAddress('alpha'),
        'hello',
        question,
    )
    assert sent.content == sent.receipt.model_dump(mode='json')
    assert sent.content['message_id'] == str(received.id)

    await beta.send(RelayAddress('alpha'), 'unrelated')
    reply = await beta.send(RelayAddress('alpha'), 'answer', reply_to=received.id)
    no_match = await wait.execute(context, RelayWaitArguments(sender=RelayAddress('gamma'), timeout_seconds=0))
    assert (no_match.message, no_match.content) == (None, None)
    answer = await wait.execute(
        context, RelayWaitArguments(sender=RelayAddress('beta'), reply_to=received.id, timeout_seconds=0)
    )
    assert answer.message is not None
    assert (answer.message.id, answer.message.content) == (reply.message_id, 'answer')
    assert answer.content == answer.message.model_dump(mode='json')

    retained = await pending.execute(context, RelayPendingArguments(retain=True))
    consumed = await pending.execute(context, RelayPendingArguments())
    assert [message.content for message in retained.messages] == ['unrelated']
    assert retained.content == [message.model_dump(mode='json') for message in retained.messages]
    assert consumed.messages == retained.messages
    assert await alpha.read_pending() == ()

    listed = await contacts.execute(context, RelayContactsArguments())
    assert listed.content == [{'address': 'beta', 'display_name': 'Beta'}]
    assert [contact.address for contact in listed.contacts] == [RelayAddress('beta')]


def test_an_application_can_replace_the_tool_descriptions() -> None:
    connection = InMemoryRelay().create_connection(RelayIdentity(address=RelayAddress('a'), display_name='A'))
    descriptions = RelayToolDescriptions(
        send='Custom send',
        wait='Custom wait',
        pending='Custom pending',
        contacts='Custom contacts',
    )

    capability = RelayCapability[None](connection=connection, tool_descriptions=descriptions)

    assert [tool.description for tool in capability.contributions.tools] == [
        'Custom send',
        'Custom wait',
        'Custom pending',
        'Custom contacts',
    ]
    with pytest.raises(ValidationError):
        RelayToolDescriptions(send='')
