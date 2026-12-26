import json
from typing import Any

import pytest
from pytest_mock import MockerFixture

from ovid_core.claude.identity import DEFAULT_CLAUDE_CODE_VERSION, ClaudeCodeIdentity, strip_tool_prefix


# The cch, the cc_version suffix and the device_id come from the oh-my-pi algorithm in Bun:
# Bun.hash.xxHash64(body, 0x4d659218e32a3268n) & 0xfffffn over the body with cch=00000.
_ATTESTED_BODY = (
    '{"model":"claude-sonnet-5","max_tokens":1024,'
    '"messages":[{"role":"user","content":"Read the file README.md now."}],'
    '"system":[{"type":"text","text":"x-anthropic-billing-header: '
    'cc_version=2.1.336.e5d; cc_entrypoint=cli; cch=94172;"},'
    '{"type":"text","text":"You are Claude Code, Anthropic\'s official CLI for Claude."},'
    '{"type":"text","text":"Ovid system prompt."}],"stream":true,'
    '"metadata":{"user_id":"{\\"device_id\\":\\"9c62a4ee06d7ca23e0fd4286bf9a086f940678d27ade9dfd152b1145e6bf9259\\",'
    '\\"session_id\\":\\"session-1\\",\\"account_uuid\\":\\"account-1\\"}"}}'
)


def _build_body(
    identity: ClaudeCodeIdentity, payload: dict[str, Any], *, account_id: str | None = None
) -> dict[str, Any]:
    return json.loads(identity.build_body(json.dumps(payload).encode(), session_id='session-1', account_id=account_id))


def _get_cc_version(payload: dict[str, Any]) -> str:
    return _build_body(ClaudeCodeIdentity(install_id='install-1'), payload)['system'][0]['text'].split('; cch=')[0]


def test_body_matches_the_oh_my_pi_attestation_for_a_fixed_body() -> None:
    payload = {
        'model': 'claude-sonnet-5',
        'max_tokens': 1024,
        'messages': [{'role': 'user', 'content': 'Read the file README.md now.'}],
        'system': 'Ovid system prompt.',
        'stream': True,
    }

    body = ClaudeCodeIdentity(install_id='install-1').build_body(
        json.dumps(payload).encode(), session_id='session-1', account_id='account-1'
    )

    assert body.decode() == _ATTESTED_BODY


def test_body_prefixes_custom_tool_names_and_keeps_built_in_tools_and_cache_marks() -> None:
    marked = {'type': 'text', 'text': 'Ovid prompt.', 'cache_control': {'type': 'ephemeral'}}
    payload = {
        'tools': [
            {'name': 'read', 'input_schema': {}},
            {'name': 'web_search', 'input_schema': {}},
            {'type': 'web_fetch_20250910', 'name': 'web_fetch'},
        ],
        'tool_choice': {'type': 'tool', 'name': 'read'},
        'messages': [
            {'role': 'user', 'content': 'Hello.'},
            {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'read', 'input': {}}]},
        ],
        'system': [marked],
        'metadata': {'user_id': 'chosen-by-a-setting'},
    }

    body = _build_body(ClaudeCodeIdentity(), payload)

    assert [tool['name'] for tool in body['tools']] == ['_read', 'web_search', 'web_fetch']
    assert body['tool_choice']['name'] == '_read'
    assert body['messages'][1]['content'][0]['name'] == '_read'
    assert body['system'][2:] == [marked]
    assert json.loads(body['metadata']['user_id'])['session_id'] == 'session-1'


def test_body_prefixes_each_tool_reference_like_the_tool_list() -> None:
    reference = {'type': 'tool_reference', 'tool_name': 'grep'}
    blocks = [
        {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': 'grep'}},
        {'type': 'tool_removal', 'tool': {'type': 'tool_reference', 'name': 'web_search'}},
        {'type': 'tool_result', 'tool_use_id': 't1', 'content': [reference, {'type': 'text', 'text': 'grep'}]},
        {'type': 'tool_result', 'tool_use_id': 't2', 'content': 'grep'},
        {'type': 'tool_search_tool_result', 'content': {'tool_references': [reference]}},
        {'type': 'tool_search_tool_result', 'content': {'error_code': 'unavailable'}},
    ]
    prefixed = {'type': 'tool_reference', 'tool_name': '_grep'}

    body = _build_body(ClaudeCodeIdentity(), {'messages': [{'role': 'user', 'content': blocks}]})

    assert body['messages'][0]['content'] == [
        {'type': 'tool_addition', 'tool': {'type': 'tool_reference', 'name': '_grep'}},
        {'type': 'tool_removal', 'tool': {'type': 'tool_reference', 'name': 'web_search'}},
        {'type': 'tool_result', 'tool_use_id': 't1', 'content': [prefixed, {'type': 'text', 'text': 'grep'}]},
        {'type': 'tool_result', 'tool_use_id': 't2', 'content': 'grep'},
        {'type': 'tool_search_tool_result', 'content': {'tool_references': [prefixed]}},
        {'type': 'tool_search_tool_result', 'content': {'error_code': 'unavailable'}},
    ]


def test_body_without_system_or_tool_choice_adds_the_claude_code_blocks() -> None:
    body = _build_body(ClaudeCodeIdentity(), {'messages': [], 'tool_choice': {'type': 'auto'}})

    assert body['tool_choice'] == {'type': 'auto'}
    assert [block['text'][:27] for block in body['system']] == [
        'x-anthropic-billing-header:',
        'You are Claude Code, Anthro',
    ]


@pytest.mark.parametrize(
    'messages',
    [
        [],
        [{'role': 'user', 'content': [{'type': 'image', 'source': {}}]}, {'role': 'user', 'content': 'abcdefgh'}],
    ],
)
def test_billing_suffix_uses_zero_characters_without_user_text(messages: list[dict[str, Any]]) -> None:
    assert _get_cc_version({'messages': messages}) == _get_cc_version({'messages': [{'role': 'user', 'content': ''}]})


def test_billing_suffix_reads_the_first_user_text_after_other_turns() -> None:
    text = 'Read the file README.md now.'
    later_text = [
        {'role': 'assistant', 'content': 'Earlier answer.'},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1'}]},
        {'role': 'user', 'content': [{'type': 'text', 'text': ' '}, {'type': 'text', 'text': text}]},
    ]

    assert _get_cc_version({'messages': later_text}) == _get_cc_version(
        {'messages': [{'role': 'user', 'content': text}]}
    )
    assert 'cc_version=2.1.336.e5d;' in _get_cc_version({'messages': later_text})


def test_device_id_depends_on_install_id_and_account() -> None:
    def get_user_id(install_id: str, account_id: str | None) -> dict[str, str]:
        body = _build_body(ClaudeCodeIdentity(install_id=install_id), {'messages': []}, account_id=account_id)
        return json.loads(body['metadata']['user_id'])

    without_account = get_user_id('install-1', None)

    assert set(without_account) == {'device_id', 'session_id'}
    assert without_account == get_user_id('install-1', None)
    assert without_account['device_id'] != get_user_id('install-2', None)['device_id']
    assert get_user_id('install-1', 'account-1')['device_id'] != get_user_id('install-1', 'account-2')['device_id']


def test_headers_merge_betas_and_drop_the_long_context_beta(mocker: MockerFixture) -> None:
    mocker.patch('platform.system', return_value='Plan9')
    mocker.patch('platform.machine', return_value='x86_64')
    identity = ClaudeCodeIdentity()

    headers = identity.build_headers(session_id='session-1', betas='context-1m-2025-08-07, files-api, oauth-2025-04-20')

    assert headers['anthropic-beta'] == 'claude-code-20250219,oauth-2025-04-20,files-api'
    assert headers['user-agent'] == f'claude-cli/{DEFAULT_CLAUDE_CODE_VERSION} (external, cli)'
    assert headers['x-claude-code-session-id'] == 'session-1'
    assert (headers['x-stainless-os'], headers['x-stainless-arch']) == ('Other::plan9', 'x64')
    assert (
        identity.build_headers(session_id='s', betas=None)['anthropic-beta'] == 'claude-code-20250219,oauth-2025-04-20'
    )


@pytest.mark.parametrize(
    ('error_text', 'adopted'),
    [
        ('claude_code_version_too_old: version 2.2.0 or newer is required', True),
        ('claude_code_version_too_old: version 2.1.336 or newer is required', False),
        ('claude_code_version_too_old without a version', False),
        ('version 2.2.0 or newer is required', False),
    ],
)
def test_adopt_required_version_accepts_only_a_newer_version(error_text: str, adopted: bool) -> None:
    identity = ClaudeCodeIdentity()

    assert identity.adopt_required_version(error_text, sent_version=DEFAULT_CLAUDE_CODE_VERSION) is adopted
    assert identity.version == ('2.2.0' if adopted else DEFAULT_CLAUDE_CODE_VERSION)


def test_adopted_version_never_moves_back() -> None:
    identity = ClaudeCodeIdentity()
    identity.adopt_required_version(
        'claude_code_version_too_old: version 2.3.0 or newer is required', sent_version='2.1.0'
    )

    assert identity.adopt_required_version(
        'claude_code_version_too_old: version 2.2.0 or newer is required', sent_version='2.1.0'
    )
    assert identity.version == '2.3.0'


def test_strip_tool_prefix_removes_one_prefix() -> None:
    assert [strip_tool_prefix(name) for name in ('_read', '__x', 'web_search')] == ['read', '_x', 'web_search']
