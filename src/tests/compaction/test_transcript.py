import base64

from ovid_core.compaction import estimate_message_tokens, find_previous_summary, serialize_conversation
from ovid_core.compaction.summarizing import find_cut_point
from ovid_core.messages import (
    AgentMessage,
    AudioUrl,
    BinaryContent,
    CapabilityLoadCallPart,
    CapabilityLoadReturnPart,
    CompactionPart,
    DocumentUrl,
    FilePart,
    ImageUrl,
    NativeToolCallPart,
    NativeToolReturnPart,
    OpaqueRequestPart,
    OpaqueResponsePart,
    RetryPromptPart,
    SystemPromptPart,
    TextContent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
    VideoUrl,
)
from ovid_core.usage import RequestUsage


_PNG = b'\x89PNG\xfb\xff'
_INLINE = BinaryContent(data=base64.b64encode(_PNG), media_type='image/png')
_TOOL_IMAGE = {'kind': 'binary', 'data': base64.urlsafe_b64encode(_PNG).decode(), 'media_type': 'image/png'}
_REQUEST = AgentMessage(
    role='request',
    parts=(
        UserPromptPart(
            content=(
                TextContent(content='Compare these.'),
                ImageUrl(url='https://cdn.example.com/a.png?signature=secret'),
                DocumentUrl(url='https://docs.example.com/report', media_type='application/pdf'),
                AudioUrl(url='data:audio/wav;base64,QUJDRA=='),
                VideoUrl(url='http://[broken'),
                _INLINE,
            )
        ),
        ToolReturnPart(
            tool_name='screenshot',
            content=[
                _TOOL_IMAGE,
                {'note': 3, 'files': {'a': {'kind': 'image-url', 'url': 'https://files.example.com/a'}}},
            ],
            tool_call_id='shot',
            content_file_digests=(),
        ),
        OpaqueRequestPart(
            part_kind='user-prompt',
            payload={
                'part_kind': 'user-prompt',
                'content': [
                    'See the upload.',
                    {'kind': 'uploaded-file', 'file_id': 'file-9', 'media_type': 'application/pdf'},
                ],
            },
        ),
    ),
)
_RESPONSE = AgentMessage(
    role='response',
    parts=(
        NativeToolCallPart(tool_name='web_search', arguments={'query': 'ovid'}, tool_call_id='native-1'),
        NativeToolReturnPart(
            tool_name='web_search',
            content={
                'results': [
                    {'kind': 'binary', 'data': 'iVBORvv_'},
                    {'kind': 'uploaded-file', 'file_id': 'file-3'},
                    {'kind': 'binary', 'media_type': 'image/png'},
                ]
            },
            tool_call_id='native-1',
            outcome='failed',
        ),
        FilePart(content=_INLINE),
        OpaqueResponsePart(part_kind='future-part', payload={'part_kind': 'future-part', 'data': 'iVBORvv_'}),
        TextPart(content='Done.'),
    ),
    request_usage=RequestUsage(),
)


def test_transcript_shows_each_file_as_a_placeholder_without_file_data_or_addresses() -> None:
    serialized = serialize_conversation((_REQUEST, _RESPONSE))

    assert serialized.split('\n\n') == [
        '[User]: Compare these.\n[image_url: cdn.example.com]\n[document_url: application/pdf]\n'
        '[audio_url: unknown host]\n[video_url: unknown host]\n[binary: image/png, 6 bytes]',
        '[Tool result screenshot]: ["[binary: image/png, 6 bytes]",'
        '{"note":3,"files":{"a":"[image-url: files.example.com]"}}]',
        '[User]: ["See the upload.","[uploaded-file: application/pdf]"]',
        '[Assistant native tool call]: web_search({"query":"ovid"})',
        '[Native tool result web_search (failed)]: {"results":["[binary: unknown media type, 6 bytes]",'
        '"[uploaded-file: unknown media type]",{"kind":"binary","media_type":"image/png"}]}',
        '[Assistant file]: [binary: image/png, 6 bytes]',
        '[Provider part]: future-part',
        '[Assistant]: Done.',
    ]
    assert find_previous_summary((AgentMessage(role='request', parts=(_REQUEST.parts[0],)),)) == (None, 0)


def test_token_estimate_adds_a_fixed_cost_for_each_image_and_none_for_other_files() -> None:
    document = AgentMessage(
        role='response',
        parts=(FilePart(content=BinaryContent(data=base64.b64encode(b'%PDF'), media_type='application/pdf')),),
        request_usage=RequestUsage(),
    )
    plain = AgentMessage(
        role='request',
        parts=(
            UserPromptPart(content='abcd'),
            ToolReturnPart(tool_name='read', content='efgh', tool_call_id='read'),
        ),
    )

    assert estimate_message_tokens(_REQUEST) == (len(serialize_conversation((_REQUEST,))) + 3) // 4 + 4 * 1_600
    assert estimate_message_tokens(_RESPONSE) == (len(serialize_conversation((_RESPONSE,))) + 3) // 4 + 1_600
    assert estimate_message_tokens(document) == 13
    assert estimate_message_tokens(plain) == 10


def test_token_estimate_counts_full_tool_results_and_thinking_so_a_cut_point_exists() -> None:
    calls = tuple(
        message
        for index in range(11)
        for message in (
            AgentMessage(
                role='response',
                parts=(ToolCallPart(tool_name='read', arguments={}, tool_call_id=f'call-{index}'),),
                request_usage=RequestUsage(),
            ),
            AgentMessage(
                role='request',
                parts=(ToolReturnPart(tool_name='read', content='x' * 60_000, tool_call_id=f'call-{index}'),),
            ),
        )
    )
    history = (AgentMessage(role='request', parts=(UserPromptPart(content='Read all.'),)), *calls)
    thinking = AgentMessage(role='response', parts=(ThinkingPart(content='t' * 40_000),), request_usage=RequestUsage())
    native = AgentMessage(
        role='response',
        parts=(NativeToolReturnPart(tool_name='web', content={'text': 'n' * 40_000}, tool_call_id='native'),),
        request_usage=RequestUsage(),
    )

    assert find_cut_point(history, start=0, keep_recent_tokens=20_000) == 21
    assert estimate_message_tokens(thinking) == 10_000
    assert 10_000 < estimate_message_tokens(native) < 10_020


def test_a_written_summary_counts_in_the_estimate_but_is_not_in_the_transcript() -> None:
    parts = (
        CompactionPart(content='s' * 400),
        OpaqueRequestPart(part_kind='compaction', payload={'part_kind': 'compaction', 'content': 's' * 400}),
        OpaqueRequestPart(part_kind='compaction', payload={'part_kind': 'compaction', 'content': None}),
    )
    messages = tuple(AgentMessage(role='request', parts=(part,)) for part in parts)

    assert serialize_conversation(messages) == ''
    assert [estimate_message_tokens(message) for message in messages] == [100, 100, 1]


def test_cut_points_keep_native_tools_and_file_follow_ups_together() -> None:
    messages = (
        AgentMessage(role='request', parts=(UserPromptPart(content='old request'),)),
        AgentMessage(
            role='response',
            parts=(
                NativeToolCallPart(tool_name='read', arguments={'path': 'remote.py'}, tool_call_id='native-1'),
                ToolCallPart(tool_name='read', arguments={'path': 'local.py'}, tool_call_id='read'),
            ),
            request_usage=RequestUsage(),
        ),
        AgentMessage(
            role='response',
            parts=(
                NativeToolReturnPart(tool_name='read', content='late', tool_call_id='native-1', outcome='failed'),
                ToolCallPart(tool_name='picture', arguments={}, tool_call_id='shot'),
            ),
            request_usage=RequestUsage(),
        ),
        AgentMessage(
            role='request',
            parts=(
                ToolReturnPart(tool_name='picture', content=_TOOL_IMAGE, tool_call_id='shot', content_file_digests=()),
                UserPromptPart(content=(TextContent(content='Look.'), _INLINE)),
            ),
        ),
        _RESPONSE,
    )

    assert find_cut_point(messages, start=0, keep_recent_tokens=1) == 4
    assert find_cut_point(messages[:4], start=0, keep_recent_tokens=1) == 1
    assert find_cut_point(messages[:3], start=0, keep_recent_tokens=1) == 1


def test_transcript_keeps_capability_instructions_and_marks_returned_failures() -> None:
    request = AgentMessage(
        role='request',
        parts=(
            ToolReturnPart(tool_name='read', content='path: Field required', tool_call_id='bad', outcome='retried'),
            ToolReturnPart(tool_name='bash', content='cannot resolve cwd', tool_call_id='cwd', outcome='failed'),
            CapabilityLoadReturnPart(message="Capability 'ovid_native.fff' loaded.", tool_call_id='load'),
            OpaqueRequestPart(
                part_kind='instruction-delta',
                payload={'id': 'capability:ovid_native.fff', 'content': 'Use glob for exact paths.'},
            ),
            OpaqueRequestPart(
                part_kind='instruction-delta', payload={'id': 'capability:ovid_native.ast', 'content': None}
            ),
            OpaqueRequestPart(part_kind='instruction-delta', payload={'id': 'agent', 'content': 'system prompt'}),
            OpaqueRequestPart(part_kind='instruction-baseline', payload={'instructions': []}),
            OpaqueRequestPart(part_kind='retry-feedback', payload={'content': 'Please return text or call a tool.'}),
        ),
    )

    assert serialize_conversation((request,)).split('\n\n') == [
        '[Tool result read (retried)]: path: Field required',
        '[Tool result bash (failed)]: cannot resolve cwd',
        '[Capability instructions]: Use glob for exact paths.',
        '[Retry]: Please return text or call a tool.',
    ]


def test_transcript_renders_plain_tool_content_without_metadata() -> None:
    request = AgentMessage(
        role='request',
        parts=(
            ToolReturnPart(
                tool_name='bash',
                content='ok\nCommand exited with code 0.',
                tool_call_id='bash',
                metadata={'exit_code': 0, 'wall_time_ms': 12},
            ),
        ),
    )

    assert serialize_conversation((request,)) == '[Tool result bash]: ok\nCommand exited with code 0.'


def test_transcript_covers_parts_and_truncates_tool_results() -> None:
    message = AgentMessage(
        role='request',
        parts=(ToolReturnPart(tool_name='bash', content='x' * 5_000, tool_call_id='call-1'),),
    )

    request = AgentMessage(
        role='request',
        parts=(
            SystemPromptPart(content='system'),
            UserPromptPart(content='user'),
            ToolReturnPart(tool_name='read', content='short', tool_call_id='short'),
            RetryPromptPart(content='retry', tool_call_id='retry'),
            CapabilityLoadReturnPart(instructions='capability', tool_call_id='capability-return'),
            CapabilityLoadReturnPart(instructions=None, tool_call_id='empty-capability-return'),
        ),
    )
    response = AgentMessage(
        role='response',
        parts=(
            ThinkingPart(content='private reasoning', signature='opaque'),
            TextPart(content='assistant'),
            ToolCallPart(tool_name='read', arguments={'path': 'file.py'}, tool_call_id='tool'),
            CapabilityLoadCallPart(capability_id='skill', tool_call_id='capability-call'),
            CompactionPart(content='provider summary', provider_name='anthropic'),
            CompactionPart(provider_name='openai'),
        ),
        request_usage=RequestUsage(),
    )
    serialized = serialize_conversation((message, request, response))

    assert len(serialize_conversation((message,))) < 2_200
    assert '3000 more characters truncated' in serialized
    for expected in (
        '[System]: system',
        '[User]: user',
        '[Assistant]: assistant',
        '[Assistant tool call]: read({"path":"file.py"})',
        '[Retry]: retry',
        '[Capability load]: skill',
        '[Capability instructions]: capability',
        '[Provider summary]: provider summary',
    ):
        assert expected in serialized
    assert 'private reasoning' not in serialized
