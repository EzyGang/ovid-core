import json

from pytest_mock import MockerFixture

from ovid_core.child_runs import BackgroundChildFinished
from ovid_core.redaction import SecretRedactor
from ovid_core.runtime import ConversationId
from ovid_core.server import ServerEventHub
from tests.child_runs.child_helpers import (
    ChildModel,
    StepModel,
    build_child_agent,
    build_task_call,
    create_background_runs,
    get_child_conversation_id,
    get_tool_results,
    run_parent,
    wait_for_event,
)
from tests.support.journal_consumer import TranscriptStore


_SECRET = 'sk-live-0123456789'
# The previews of the events keep 4,096 characters, so a cut before the redaction would leave a part of the key.
_LONG = f'{"x" * 4_080}{_SECRET}'


async def test_a_foreground_child_shows_no_secret_and_its_own_model_gets_the_exact_prompt() -> None:
    store, conversation_id = TranscriptStore(), ConversationId.new()
    parent, child = StepModel((build_task_call(_LONG),)), ChildModel(answer=_LONG)
    agent = await build_child_agent(parent, child, store, redactor=SecretRedactor((('key', _SECRET),)))

    run = await run_parent(agent, store, conversation_id)

    events = {event.event: json.dumps(event.payload) for event in run.child_events}
    assert events['child_run.started'].count('[secret: key]') == 1
    assert '[secret: k' in events['child_run.finished']
    assert 'sk-live' not in ''.join(events.values())
    assert get_tool_results(parent.requests[-1])['p1'].content == f'child {"x" * 4_080}[secret: key]'
    assert _SECRET in str(child.requests[0])


async def test_a_background_child_shows_no_secret_in_its_events_its_report_and_its_record(
    mocker: MockerFixture,
) -> None:
    store, hub, conversation_id = TranscriptStore(), ServerEventHub(), ConversationId.new()
    report = mocker.AsyncMock(return_value='delivered')
    service, events = create_background_runs(store, events=hub, report=report), hub.subscribe()
    prompt = f'{"x" * 190}{_SECRET}'
    call = ('task', {'profile': 'explore', 'title': _SECRET, 'prompt': prompt, 'background': True}, 'b1')
    agent = await build_child_agent(
        StepModel((call,)),
        ChildModel(answer=_LONG),
        store,
        background=service,
        redactor=SecretRedactor((('key', _SECRET),)),
    )

    await run_parent(agent, store, conversation_id)
    finished = BackgroundChildFinished.model_validate((await wait_for_event(events, 'child_run.finished')).payload)

    result = await service.collect(conversation_id, get_child_conversation_id(conversation_id, 'b1'))
    [record] = await service.list_records(conversation_id)
    assert finished.output.endswith('x[secret: k')
    assert result is not None
    assert result.content == f'child {"x" * 4_080}[secret: key]'
    assert (record.title, record.prompt) == ('[secret: key]', f'{"x" * 190}[secret: k')
    await service.aclose()
    [(_, text)] = [call.args for call in report.await_args_list]
    assert 'x[secret: k\n\nThe output has 4,' not in text
    assert 'sk-live' not in text
