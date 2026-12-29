from dataclasses import replace

import pytest

from ovid_core.errors import AgentConstructionError
from ovid_core.read import (
    ReadArguments,
    Resource,
    ResourceLimits,
    ResourceReadError,
    ResourceRequest,
    ResourceRouter,
    ResourceSource,
    ResourceSpec,
)
from tests.support.resource_consumer import (
    CountingStream,
    FakeFiles,
    FakePages,
    FakeScheme,
    FakeSheet,
    HandlerCapability,
    get_mounted_read,
    read_context,
    read_definition,
    read_factory,
    read_tool,
)


PDF = b'%PDF-one\ftwo'
LIMITS = ResourceLimits(input_bytes=1024)


async def test_two_handlers_for_one_key_fail_the_build_unless_resource_prefer_names_one() -> None:
    first = FakeScheme('acme.pr', 'pr', resource=Resource(text='acme'))
    second = FakeScheme('other.pr', 'pr', resource=Resource(text='other'))
    factory = read_factory(schemes=(first,))
    capability = HandlerCapability(schemes=(second,), formats=(FakePages(), FakePages(id='other.pages')))

    message = r"'acme.pr', 'other.pr' all claim 'pr'.*Name one handler ID in resource_prefer"
    with pytest.raises(AgentConstructionError, match=message):
        await read_tool(capability, factory=factory)
    with pytest.raises(AgentConstructionError, match=r"'pages', 'other.pages' all claim 'application/pdf'"):
        await read_tool(capability, factory=factory, resource_prefer={'pr': 'other.pr'})
    tool = await read_tool(
        capability,
        factory=factory,
        resource_prefer={'pr': 'other.pr', 'application/pdf': 'other.pages', '.pdf': 'pages'},
    )
    result = await tool.execute(read_context(), ReadArguments(path='pr://1'))

    assert str(result.content).endswith('other')


@pytest.mark.parametrize(
    ('kwargs', 'message'),
    [
        ({'schemes': (FakeScheme('one', 'x'),)}, "invalid scheme 'x'"),
        ({'schemes': (FakeScheme('one', 'Docs'),)}, "invalid scheme 'Docs'"),
        ({'schemes': (FakeScheme('one', 'local', spec=ResourceSpec(backing='file')),)}, 'has no open_source'),
        ({'schemes': (FakeScheme('one', 'aa'), FakeScheme('one', 'bb'))}, "ID 'one' is registered more than once"),
        ({'formats': (FakePages(extensions=('pdf',)),)}, "invalid key 'pdf'"),
        ({'formats': (FakePages(media_types=('PDF',)),)}, "invalid key 'PDF'"),
    ],
)
def test_router_rejects_handlers_that_cannot_serve_their_keys(kwargs: dict[str, tuple[()]], message: str) -> None:
    with pytest.raises(AgentConstructionError, match=message):
        ResourceRouter(**kwargs)


async def test_line_selectors_become_the_window_and_drive_letters_stay_paths() -> None:
    files = FakeFiles({'C:\\x.txt': b'a\nb\nc\nd\n', 'notes.txt': b'a\nb\nc\nd\n'})
    router = ResourceRouter(schemes=(files,))
    request = ResourceRequest()
    context = read_context()

    single = router.resolve_target('C:\\x.txt:2', request, context.run)
    span = router.resolve_target('file://notes.txt:2-3', request, context.run)
    count = router.resolve_target('notes.txt:3+2', ResourceRequest(limit=1), context.run)
    plain = router.resolve_target('C:\\x.txt', request, context.run)

    assert (single.url, single.request.offset, single.request.limit) == ('C:\\x.txt', 2, 1)
    assert (span.path, span.url, span.request.offset, span.request.limit) == ('file://notes.txt', 'notes.txt', 2, 2)
    assert (count.request.offset, count.request.limit) == (3, 1)
    assert (plain.url, plain.request) == ('C:\\x.txt', request)
    assert (await router.read(span, LIMITS, context)).text == 'b\nc\n'
    with pytest.raises(ResourceReadError, match='ends before it starts') as raised:
        router.resolve_target('notes.txt:3-2', request, context.run)
    assert raised.value.kind == 'unsupported'


async def test_opaque_and_none_selectors_pass_the_url_unchanged() -> None:
    router = ResourceRouter(
        schemes=(FakeScheme('mcp', 'mcp', spec=ResourceSpec(backing='virtual', selectors='opaque')),)
    )

    target = router.resolve_target('MCP://server/item:12', ResourceRequest(), read_context().run)

    assert (target.scheme, target.url, target.request.offset) == ('mcp', 'MCP://server/item:12', None)


async def test_unknown_schemes_and_missing_formats_are_unsupported() -> None:
    scheme = FakeScheme('blob', 'blob', resource=Resource(data=b'\x00', content_type='application/octet-stream'))
    router = ResourceRouter(schemes=(scheme,))
    context = read_context()

    with pytest.raises(ResourceReadError, match='No handler reads the `ftp` scheme'):
        router.resolve_target('ftp://host/file', ResourceRequest(), context.run)
    target = router.resolve_target('blob://x', ResourceRequest(), context.run)
    with pytest.raises(ResourceReadError, match='No format handler reads `application/octet-stream`'):
        await router.read(target, LIMITS, context)


async def test_scheme_bytes_use_the_media_type_then_the_url_extension_then_detection() -> None:
    by_type = FakeScheme('typed', 'typed', resource=Resource(data=PDF, content_type='Application/PDF; v=1'))
    by_extension = FakeScheme('named', 'named', resource=Resource(data=PDF, content_type='application/octet-stream'))
    by_content = FakeScheme('raw', 'raw', resource=Resource(data=PDF, content_type='application/octet-stream'))
    pages = FakePages()
    router = ResourceRouter(schemes=(by_type, by_extension, by_content), formats=(pages,))
    context = read_context()

    typed = await router.read(router.resolve_target('typed://a', ResourceRequest(), context.run), LIMITS, context)
    named = await router.read(router.resolve_target('named://a.PDF', ResourceRequest(), context.run), LIMITS, context)
    sniffed = await router.read(router.resolve_target('raw://a', ResourceRequest(), context.run), LIMITS, context)

    assert (typed.text, typed.immutable, named.text, sniffed.text) == ('one\ntwo', True, 'one\ntwo', 'one\ntwo')
    assert [(source.name, source.media_type, source.size) for source in pages.calls] == [
        ('typed://a', 'application/pdf', len(PDF)),
        ('named://a.PDF', 'application/octet-stream', len(PDF)),
        ('raw://a', 'application/octet-stream', len(PDF)),
    ]
    assert pages.heads == [b'%PDF-']


async def test_detection_reads_only_the_sniff_bytes_of_a_lazy_source() -> None:
    text = b'plain text\n' * 1000
    files = FakeFiles({'report': PDF, 'notes': text, 'huge': PDF})
    pages = FakePages()
    router = ResourceRouter(schemes=(files,), formats=(pages,))
    wide = FakeFiles({'notes': text})
    wide_router = ResourceRouter(schemes=(wide,), formats=(FakePages(sniff_bytes=100_000),))
    context = read_context()

    sniffed = await router.read(router.resolve_target('report', ResourceRequest(), context.run), LIMITS, context)
    plain = await router.read(router.resolve_target('notes', ResourceRequest(), context.run), LIMITS, context)
    large = router.resolve_target('huge', ResourceRequest(), context.run)
    await wide_router.read(wide_router.resolve_target('notes', ResourceRequest(), context.run), LIMITS, context)

    assert sniffed.text == 'one\ntwo'
    assert files.streams['report'].bytes_read == 5 + len(PDF)
    assert (plain.text, plain.immutable) == (text.decode(), False)
    assert files.streams['notes'].bytes_read == 5
    assert wide.streams['notes'].bytes_read == 8192
    assert [url for url, _ in files.resolved] == ['notes']
    with pytest.raises(ResourceReadError, match='over the input limit of 4 bytes'):
        await router.read(large, ResourceLimits(input_bytes=4), context)
    assert files.streams['huge'].bytes_read == 5


async def test_several_matching_formats_need_resource_prefer_with_the_joined_handler_ids() -> None:
    pages = FakePages()
    alternative = FakePages(id='alt.pages', media_types=('application/x-alt',), extensions=('.alt',))
    files = FakeFiles({'report': PDF})
    context = read_context()
    plain = ResourceRouter(schemes=(files,), formats=(pages, alternative))
    preferred = ResourceRouter(schemes=(files,), formats=(pages, alternative), prefer={'alt.pages|pages': 'alt.pages'})

    with pytest.raises(ResourceReadError, match=r"`alt.pages`, `pages` all match `report`.*\['alt.pages\|pages'\]"):
        await plain.read(plain.resolve_target('report', ResourceRequest(), context.run), LIMITS, context)
    resource = await preferred.read(preferred.resolve_target('report', ResourceRequest(), context.run), LIMITS, context)

    assert resource.text == 'one\ntwo'
    assert (len(alternative.calls), pages.calls) == (1, [])


async def test_formats_without_sniff_bytes_are_never_asked() -> None:
    sheet = FakeSheet()
    alone = FakeFiles({'data': b'a,b'})
    mixed = FakeFiles({'data': b'a,b'})
    context = read_context()
    alone_router = ResourceRouter(schemes=(alone,), formats=(sheet,))
    mixed_router = ResourceRouter(schemes=(mixed,), formats=(sheet, FakePages()))

    first = await alone_router.read(
        alone_router.resolve_target('data', ResourceRequest(), context.run), LIMITS, context
    )
    second = await mixed_router.read(
        mixed_router.resolve_target('data', ResourceRequest(), context.run), LIMITS, context
    )

    assert (first.text, second.text) == ('a,b', 'a,b')
    assert (alone.streams, sheet.heads) == ({}, [])


async def test_format_operations_must_be_declared() -> None:
    router = ResourceRouter(schemes=(FakeFiles({'a.pdf': PDF}),), formats=(FakePages(),))
    context = read_context()

    outline = router.resolve_target('a.pdf', ResourceRequest(operation='outline'), context.run)
    unknown = router.resolve_target('a.pdf', ResourceRequest(operation='tables'), context.run)

    assert (await router.read(outline, LIMITS, context)).text == 'one\ntwo'
    with pytest.raises(ResourceReadError, match='The `pages` format has no operation `tables`'):
        await router.read(unknown, LIMITS, context)


async def test_sources_give_a_head_without_consuming_the_data() -> None:
    stream = CountingStream(b'data')
    streamed = ResourceSource(name='s', size=4, data=stream)
    in_memory = ResourceSource(name='m', size=4, data=b'data')

    assert (await streamed.read_head(2), await streamed.read(), await streamed.read()) == (b'da', b'data', b'data')
    assert stream.bytes_read == 6
    assert (await in_memory.read_head(2), await in_memory.read()) == (b'da', b'data')


async def test_a_line_longer_than_the_text_cap_is_cut_inside_the_line() -> None:
    router = ResourceRouter(schemes=(FakeScheme('long', 'long', resource=Resource(text='abcdefghij\nnext\n')),))
    context = read_context()
    target = router.resolve_target('long://a', ResourceRequest(), context.run)

    resource = await router.read(target, ResourceLimits(output_chars=4), context)

    assert (resource.text, resource.truncated, resource.next_offset) == ('abcd', True, 2)


async def test_handlers_of_a_deferred_capability_follow_its_availability() -> None:
    scheme = FakeScheme('lazy', 'lazy', resource=Resource(data=PDF, content_type='application/pdf'), doc='lazy docs')
    capability = replace(HandlerCapability(id='lazy', schemes=(scheme,), formats=(FakePages(),)), defer_loading=True)
    router = ResourceRouter(capabilities=(capability,))
    inactive = read_context(inactive=frozenset({'lazy'}))
    active = read_context()

    with pytest.raises(ResourceReadError, match='needs the capability `lazy`. Load it first.'):
        router.resolve_target('lazy://a', ResourceRequest(), inactive.run)
    target = router.resolve_target('lazy://a', ResourceRequest(), active.run)
    with pytest.raises(ResourceReadError, match='No format handler'):
        await router.read(target, LIMITS, replace(active, run=inactive.run))

    assert (await router.read(target, LIMITS, active)).text == 'one\ntwo'
    assert router.build_instructions(inactive.run) is None
    assert router.build_instructions(active.run) == (
        'The `read` tool reads local paths and these resource URLs:\n'
        '- `lazy://`: lazy docs\n'
        'The `read` tool renders these content formats:\n'
        '- `pages`: application/pdf, .pdf'
    )


async def test_instructions_list_documented_schemes_only() -> None:
    documented = FakeScheme('docs', 'docs', doc='reads the docs')
    capability = HandlerCapability(schemes=(documented, FakeScheme('hidden', 'hidden')))
    prepared = await read_factory().prepare(read_definition(capability))
    read = get_mounted_read(prepared)
    instruction = read.contributions.instructions[0]

    assert not isinstance(instruction, str)
    assert instruction(read_context().run) == (
        'The `read` tool reads local paths and these resource URLs:\n- `docs://`: reads the docs'
    )
    assert [descriptor.resource_schemes for descriptor in prepared.context.capabilities] == [('docs', 'hidden'), ()]
    assert prepared.context.capabilities[1].dynamic_instructions == 1
