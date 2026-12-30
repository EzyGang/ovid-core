import json
import os
import stat
from pathlib import Path

import pytest

from ovid_core.messages import AgentMessage, ImageUrl, TextContent, TextPart, ThinkingPart, ToolCallPart, UserPromptPart
from ovid_core.messages.redaction import redact_message
from ovid_core.redaction import SecretRedactor, StreamRedactor
from ovid_core.usage import RequestUsage


_KEY_LINES = ('MIIEvQIBADANBgkqhkiG9w0BAQEF', 'AASCBKcwggSjAgEAAoIBAQC7VJTU', 'Qw==')
_PEM = '\n'.join(('-----BEGIN PRIVATE KEY-----', *_KEY_LINES, '-----END PRIVATE KEY-----\n'))


def test_the_longest_value_goes_first_and_a_short_value_stays() -> None:
    redactor = SecretRedactor((('short', 'secret-value'), ('long', 'secret-value-long'), ('tiny', 'abc1234')))

    assert redactor.redact('secret-value-long secret-value abc1234') == '[secret: long] [secret: short] abc1234'
    assert redactor.redact('secret-valu') == 'secret-valu'


def test_a_label_never_changes_when_another_value_occurs_in_it() -> None:
    redactor = SecretRedactor((('password-one', 'hunter-two-22'), ('name', 'password-one')))

    assert redactor.redact('hunter-two-22 password-one') == '[secret: password-one] [secret: name]'


def test_the_first_label_of_an_own_secret_is_found_and_another_label_is_not() -> None:
    redactor = SecretRedactor((('one', 'hunter-two-22'), ('two', 'hunter-two-33')))

    assert redactor.find_label('[secret: other] [secret: two] [secret: one]') == '[secret: two]'
    assert redactor.find_label('[secret: other] hunter-two-22') is None
    assert SecretRedactor().find_label('[secret: one]') is None


def test_an_update_applies_at_once_and_keeps_the_first_name_and_the_old_values() -> None:
    redactor = SecretRedactor((('first', 'token-number-one'),))

    redactor.update((('other', 'token-number-one'), ('second', 'token-number-two')))
    redactor.update(())

    assert redactor.redact('token-number-one token-number-two') == '[secret: first] [secret: second]'


def test_the_environment_gives_the_provider_keys_and_the_extra_names_only() -> None:
    environment = {'OPENAI_API_KEY': 'provider-key', 'DEPLOY_TOKEN': 'deploy-token', 'HOME': '/home/user-name'}

    redactor = SecretRedactor.from_environment(environment, extra_names=('DEPLOY_TOKEN', 'MISSING_TOKEN'))

    assert redactor.redact('provider-key deploy-token /home/user-name') == (
        '[secret: OPENAI_API_KEY] [secret: DEPLOY_TOKEN] /home/user-name'
    )
    assert SecretRedactor.from_environment(environment).redact('deploy-token') == 'deploy-token'


def test_structured_values_lose_the_secret_in_strings_and_keys_only() -> None:
    redactor = SecretRedactor((('key', 'secret-value'),))

    value = redactor.redact_json({'secret-value': ['a secret-value', 3, None, {'n': 1.5}], 'plain': True})

    assert value == {'[secret: key]': ['a [secret: key]', 3, None, {'n': 1.5}], 'plain': True}


@pytest.mark.parametrize('ascii_only', (True, False))
def test_a_value_inside_json_text_is_found_after_the_escapes(ascii_only: bool) -> None:
    redactor = SecretRedactor((('password', 'pä"ss\\word\n1'),))

    text = json.dumps({'password': 'pä"ss\\word\n1', 'user': 'pat'}, ensure_ascii=ascii_only)

    assert json.loads(redactor.redact(text)) == {'password': '[secret: password]', 'user': 'pat'}


def test_a_key_file_with_line_prefixes_loses_each_long_line_and_keeps_its_number_of_lines() -> None:
    redactor = SecretRedactor((('deploy', _PEM),))

    numbered = redactor.redact('\n'.join(f'{number}:{line}' for number, line in enumerate(_PEM.splitlines(), 1)))
    plain = redactor.redact(f'before\n{_PEM}after\n')

    assert numbered == (
        '1:-----BEGIN PRIVATE KEY-----\n2:[secret: deploy]\n3:[secret: deploy]\n4:Qw==\n5:-----END PRIVATE KEY-----'
    )
    assert plain == 'before\n' + '\n'.join(['[secret: deploy]'] * 6) + 'after\n'
    assert redactor.redact('-----BEGIN PRIVATE KEY-----') == '-----BEGIN PRIVATE KEY-----'


@pytest.mark.parametrize(
    ('text', 'start', 'end', 'expected'),
    (
        ('head sk-live-01', False, True, 'head [secret: key]'),
        ('-0123456789 tail', True, False, '[secret: key] tail'),
        ('-0123456789 x sk-live-0', True, True, '[secret: key] x [secret: key]'),
        ('head sk-li', False, True, 'head sk-li'),
        ('6789 tail', True, False, '6789 tail'),
        ('sk-live-01 and -0123456789', False, False, 'sk-live-01 and -0123456789'),
        ('sk-live-0123456789', True, True, '[secret: key]'),
    ),
)
def test_a_part_of_a_value_at_a_cut_is_replaced(text: str, start: bool, end: bool, expected: str) -> None:
    redactor = SecretRedactor((('key', 'sk-live-0123456789'),))

    assert redactor.redact_cut(text, start=start, end=end) == expected


@pytest.mark.parametrize('size', range(1, 20))
def test_a_stream_hides_a_value_at_each_split(size: int) -> None:
    text = 'Use abcdefgh12 or abcdefgh or abcdefgabcdefgh.'
    stream = StreamRedactor(SecretRedactor((('short', 'abcdefgh'), ('long', 'abcdefgh12'))))

    parts = [stream.feed(text[start : start + size]) for start in range(0, len(text), size)]
    parts.append(stream.flush())

    assert ''.join(parts) == 'Use [secret: long] or [secret: short] or abcdefg[secret: short].'
    assert stream.flush() == ''


def test_a_stream_keeps_a_complete_value_whole_when_its_end_can_start_another_value() -> None:
    stream = StreamRedactor(SecretRedactor((('first', 'start-middle'), ('second', 'middle-end'))))

    parts = (stream.feed('start-middle'), stream.feed('-end'), stream.flush())

    assert parts == ('[secret: first]', '-end', '')


def test_a_stream_holds_only_a_text_that_can_continue() -> None:
    stream = StreamRedactor(SecretRedactor((('key', 'sk-live-0123'),)))

    assert [stream.feed(text) for text in ('plain. ', 'It is', ' fine', ' sk-', 'other')] == [
        'plain. ',
        'It i',
        's fine',
        ' ',
        'sk-other',
    ]


def test_a_file_is_rewritten_and_keeps_bytes_that_are_no_text(tmp_path: Path) -> None:
    path = tmp_path / 'output.txt'
    path.write_bytes(b'\xff one\r\nsecret-value\r\nsecret-val')
    redactor = SecretRedactor((('key', 'secret-value'),))

    redactor.redact_file(path)

    assert path.read_bytes() == b'\xff one\r\n[secret: key]\r\nsecret-val'
    assert [item.name for item in tmp_path.iterdir()] == ['output.txt']


@pytest.mark.skipif(os.name != 'posix', reason='Windows has no POSIX file modes')
def test_a_rewritten_file_is_readable_only_by_the_owner(tmp_path: Path) -> None:
    path = tmp_path / 'output.txt'
    path.write_text('text')
    path.chmod(0o644)

    SecretRedactor().redact_file(path)

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_file_that_cannot_be_read_leaves_no_copy(tmp_path: Path) -> None:
    folder = tmp_path / 'folder'
    folder.mkdir()

    # Windows gives a `PermissionError` for a folder.
    with pytest.raises((IsADirectoryError, PermissionError)):
        SecretRedactor().redact_file(folder)

    assert [item.name for item in tmp_path.iterdir()] == ['folder']


def test_a_message_for_display_has_no_secret_in_a_text_and_keeps_its_other_data() -> None:
    redactor = SecretRedactor((('key', 'secret-value'),))
    image = ImageUrl(url='https://example.com/a.png')
    request = AgentMessage(
        role='request',
        parts=(
            UserPromptPart(content='Use secret-value.'),
            UserPromptPart(content=(TextContent(content='secret-value'), image)),
        ),
        instructions='Keep secret-value.',
    )
    response = AgentMessage(
        role='response',
        parts=(
            TextPart(content='I use secret-value.'),
            ThinkingPart(content='secret-value?', signature='signed'),
            ToolCallPart(tool_name='bash', arguments='{"command": "echo secret-value"}', tool_call_id='call-1'),
        ),
        request_usage=RequestUsage(),
    )

    shown_request, shown_response = redact_message(request, redactor), redact_message(response, redactor)

    assert shown_request.instructions == 'Keep [secret: key].'
    assert shown_request.parts == (
        UserPromptPart(content='Use [secret: key].'),
        UserPromptPart(content=(TextContent(content='[secret: key]'), image)),
    )
    assert shown_response.instructions is None
    assert shown_response.parts == (
        TextPart(content='I use [secret: key].'),
        ThinkingPart(content='[secret: key]?', signature='signed'),
        ToolCallPart(tool_name='bash', arguments='{"command": "echo [secret: key]"}', tool_call_id='call-1'),
    )
