from base64 import b64encode
from dataclasses import replace

import pytest
from pydantic import ValidationError

from ovid_core.errors import ToolApprovalRequired
from ovid_core.messages.content import BinaryContent, ImageUrl
from ovid_core.read import ReadArguments, Resource, ResourceLimits, ResourceReadError, ResourceSpec
from ovid_core.redaction import SecretRedactor
from ovid_core.tools import ToolEffect
from tests.support.resource_consumer import (
    FakeFiles,
    FakePages,
    FakeScheme,
    FakeSheet,
    HandlerCapability,
    read_context,
    read_tool,
)


PDF = b'%PDF-one\ftwo\fthree\ffour\ffive'


async def test_capability_handlers_serve_text_and_rendered_bytes() -> None:
    report = FakeScheme('docs.report', 'report', resource=Resource(data=PDF, content_type='application/pdf'))
    capability = HandlerCapability(schemes=(FakeScheme('docs', 'docs'), report), formats=(FakePages(),))
    tool = await read_tool(capability)

    text = await tool.execute(read_context(), ReadArguments(path='docs://guide'))
    rendered = await tool.execute(read_context(), ReadArguments(path='report://q3'))

    assert tool.id == 'read'
    assert tool.effect == ToolEffect(kind='read', replay='safe')
    assert tool.approval.required is False
    assert text.content == 'URL: docs://guide\nContent type: text/plain\nWindow: from 1 of 1\n\nscheme text'
    assert text.metadata['immutable'] is False
    assert text.metadata['scheme'] == 'docs'
    assert rendered.content == (
        'URL: report://q3\nContent type: text/plain\nWindow: from 1 of 5\n\none\ntwo\nthree\nfour\nfive'
    )
    assert rendered.metadata['immutable'] is True


async def test_expected_read_errors_are_diagnostic_text_and_other_errors_fail_the_tool() -> None:
    locked = FakeScheme('vault', 'vault', error=ResourceReadError('encrypted', 'The vault is locked'))
    broken = FakeScheme('broken', 'broken', error=RuntimeError('handler bug'))
    tool = await read_tool(HandlerCapability(schemes=(locked, broken)))

    result = await tool.execute(read_context(), ReadArguments(path='vault://secret'))

    assert result.content == 'Cannot read `vault://secret` (encrypted): The vault is locked'
    assert result.metadata == {'url': 'vault://secret', 'error': 'encrypted'}
    with pytest.raises(RuntimeError, match='handler bug'):
        await tool.execute(read_context(), ReadArguments(path='broken://x'))


async def test_page_cap_truncates_and_the_next_offset_reads_the_next_window() -> None:
    files = FakeFiles({'report.pdf': PDF})
    tool = await read_tool(HandlerCapability(schemes=(files,), formats=(FakePages(),)), limits=ResourceLimits(pages=2))

    first = await tool.execute(read_context(), ReadArguments(path='report.pdf'))
    second = await tool.execute(read_context(), ReadArguments(path='report.pdf', offset=3))

    assert first.content == (
        'URL: report.pdf\nContent type: text/plain\nWindow: from 1 of 5\n\none\ntwo\n'
        'A read limit cut this window.\n'
        "Read the next window with read(path='report.pdf', offset=3)."
    )
    assert (first.metadata['truncated'], first.metadata['next_offset']) == (True, 3)
    assert second.content.splitlines()[4:6] == ['three', 'four']
    assert second.metadata['next_offset'] == 5
    assert files.resolved == []


async def test_row_and_column_caps_truncate_and_give_the_next_offset() -> None:
    files = FakeFiles({'data.csv': b'a,b,c\nd,e,f\ng,h,i'})
    capability = HandlerCapability(schemes=(files,), formats=(FakeSheet(),))
    tool = await read_tool(capability, limits=ResourceLimits(rows=2, columns=2))

    first = await tool.execute(read_context(), ReadArguments(path='data.csv'))
    second = await tool.execute(read_context(), ReadArguments(path='data.csv', offset=first.metadata['next_offset']))

    assert first.content.splitlines()[4:6] == ['a,b', 'd,e']
    assert (first.metadata['truncated'], first.metadata['next_offset']) == (True, 3)
    assert second.content.splitlines()[4] == 'g,h'
    assert (second.metadata['truncated'], second.metadata['next_offset']) == (True, None)


async def test_text_cap_truncates_whole_lines_and_the_next_offset_continues() -> None:
    lines = Resource(text='alpha\nbravo\ncharlie\ndelta\n')
    tool = await read_tool(
        HandlerCapability(schemes=(FakeScheme('notes', 'notes', resource=lines),)),
        limits=ResourceLimits(output_chars=14),
    )

    first = await tool.execute(read_context(), ReadArguments(path='notes://n', limit=3))
    second = await tool.execute(read_context(), ReadArguments(path='notes://n', offset=3, limit=3))

    assert first.content.endswith(
        'alpha\nbravo\n\nA read limit cut this window.\n'
        "Read the next window with read(path='notes://n', offset=3, limit=3)."
    )
    assert second.content == 'URL: notes://n\nContent type: text/plain\nWindow: from 3 of 4\n\ncharlie\ndelta\n'
    assert (second.metadata['offset'], second.metadata['next_offset'], second.metadata['total']) == (3, None, 4)


async def test_a_text_cap_in_the_middle_of_a_line_leaves_no_part_of_a_secret() -> None:
    line = Resource(text=f'{"x" * 20}secret-value')
    tool = await read_tool(
        HandlerCapability(schemes=(FakeScheme('notes', 'notes', resource=line),)),
        limits=ResourceLimits(output_chars=28),
    )
    context = replace(read_context(), redactor=SecretRedactor((('key', 'secret-value'),)))

    result = await tool.execute(context, ReadArguments(path='notes://n'))

    assert f'\n{"x" * 20}[secret:\n' in str(result.content)


async def test_source_over_the_input_cap_is_diagnostic_text_and_the_format_is_not_called() -> None:
    pages = FakePages()
    capability = HandlerCapability(schemes=(FakeFiles({'big.pdf': PDF}),), formats=(pages,))
    tool = await read_tool(capability, limits=ResourceLimits(input_bytes=8))

    result = await tool.execute(read_context(), ReadArguments(path='big.pdf'))

    assert result.content == (
        f'Cannot read `big.pdf` (too_large): The source has {len(PDF)} bytes, over the input limit of 8 bytes'
    )
    assert pages.calls == []


async def test_remote_scheme_asks_for_approval_and_the_approved_call_reads() -> None:
    remote = FakeScheme('acme.pr', 'pr', spec=ResourceSpec(backing='remote'))
    local = FakeScheme('notes', 'notes')
    tool = await read_tool(HandlerCapability(schemes=(remote, local)))

    with pytest.raises(ToolApprovalRequired) as raised:
        await tool.execute(read_context(), ReadArguments(path='pr://123'))
    approved = await tool.execute(read_context(approved=True), ReadArguments(path='pr://123'))
    virtual = await tool.execute(read_context(), ReadArguments(path='notes://n'))

    assert remote.spec.read_tier == 'ask'
    assert ResourceSpec(backing='remote', read_tier='automatic').read_tier == 'automatic'
    assert raised.value.metadata == {'scheme': 'pr', 'url': 'pr://123'}
    assert [url for url, _ in remote.calls] == ['pr://123']
    assert str(approved.content).endswith('scheme text')
    assert str(virtual.content).endswith('scheme text')


async def test_local_path_without_a_file_handler_is_diagnostic_text() -> None:
    tool = await read_tool()

    result = await tool.execute(read_context(), ReadArguments(path='notes.txt'))

    assert result.content == (
        'Cannot read `notes.txt` (unsupported): Local file reads need a file handler, for example `ovid_native.files`'
    )


async def test_returned_files_reach_the_result_and_files_over_the_cap_are_dropped() -> None:
    small = BinaryContent(data=b64encode(b'png'), media_type='image/png')
    large = BinaryContent(data=b64encode(b'x' * 9), media_type='image/png')
    linked = ImageUrl(url='https://example.com/a.png')
    resource = Resource(text='figure', files=(small, large, linked))
    tool = await read_tool(
        HandlerCapability(schemes=(FakeScheme('figures', 'figure', resource=resource),)),
        limits=ResourceLimits(file_bytes=8),
    )

    result = await tool.execute(read_context(), ReadArguments(path='figure://1'))

    assert result.files == (small, linked)
    assert result.metadata['dropped_files'] == 1
    assert str(result.content).endswith('figure\nDropped 1 returned files over the file limit of 8 bytes.')


async def test_format_text_over_the_output_limit_is_cut_and_keeps_the_handler_window() -> None:
    capability = HandlerCapability(schemes=(FakeFiles({'report.pdf': PDF}),), formats=(FakePages(),))
    tool = await read_tool(capability, limits=ResourceLimits(pages=2, output_chars=5))

    result = await tool.execute(read_context(), ReadArguments(path='report.pdf'))

    assert result.content == (
        'URL: report.pdf\nContent type: text/plain\nWindow: from 1 of 5\n\none\nt\n'
        'A read limit cut this window.\n'
        'The handler returned more than the output limit of 5 characters; the text was cut.\n'
        "Read the next window with read(path='report.pdf', offset=3)."
    )
    assert (result.metadata['offset'], result.metadata['next_offset'], result.metadata['truncated']) == (1, 3, True)


async def test_an_unframed_resource_is_the_whole_text_and_names_its_own_continuation() -> None:
    text = '[notes.txt]\n1:one\n[Read limit reached. Continue with notes.txt:2-3]'
    large = BinaryContent(data=b64encode(b'x' * 9), media_type='image/png')
    plain = Resource(text=text, offset=1, next_offset=2, truncated=True, framed=False)
    with_file = plain.model_copy(update={'files': (large,)})
    capability = HandlerCapability(
        schemes=(FakeScheme('plain', 'plain', resource=plain), FakeScheme('file', 'withfile', resource=with_file))
    )
    tool = await read_tool(capability, limits=ResourceLimits(file_bytes=8, output_chars=10))

    result = await tool.execute(read_context(), ReadArguments(path='plain://notes'))
    dropped = await tool.execute(read_context(), ReadArguments(path='withfile://notes'))

    assert result.content == text
    assert (result.metadata['next_offset'], result.metadata['truncated']) == (2, True)
    assert dropped.content == f'{text}\nDropped 1 returned files over the file limit of 8 bytes.'
    with pytest.raises(ValidationError, match='must select its own window'):
        Resource(text=text, framed=False)
