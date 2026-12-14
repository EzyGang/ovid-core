from datetime import timedelta
from pathlib import Path

import pytest
from pytest_mock import MockerFixture

from ovid_core.artifacts import Artifact, ArtifactSchemeHandler, FileArtifactStore
from ovid_core.capabilities import OutputLimitBand, ToolOutputLimitsCapability
from ovid_core.read import ResourceLimits, ResourceReadError, ResourceRequest
from ovid_core.runtime import ConversationId
from tests.support.resource_consumer import read_context


_LINES = 200_000


def _create_handler(root: Path) -> tuple[FileArtifactStore, ArtifactSchemeHandler]:
    store = FileArtifactStore(root, keep_for=timedelta(days=7))
    capability = ToolOutputLimitsCapability[None](bands=(OutputLimitBand(over=10, action='spill'),), artifacts=store)
    handler = capability.contributions.resource_schemes[0]
    assert isinstance(handler, ArtifactSchemeHandler)

    return store, handler


async def test_a_line_window_of_a_large_artifact_names_its_next_offset_and_total(tmp_path: Path) -> None:
    store, handler = _create_handler(tmp_path)
    context = read_context()
    text = ''.join(f'line {index}\n' for index in range(1, _LINES + 1))
    artifact = await store.write_artifact(context.run.conversation_id, text)

    middle = await handler.resolve(
        artifact.address, ResourceRequest(offset=100_000, limit=3), ResourceLimits(), context
    )
    last = await handler.resolve(artifact.address, ResourceRequest(offset=_LINES), ResourceLimits(), context)
    after = await handler.resolve(artifact.address, ResourceRequest(offset=_LINES + 5), ResourceLimits(), context)
    capped = await handler.resolve(artifact.address, ResourceRequest(), ResourceLimits(output_chars=30), context)

    assert (middle.text, middle.offset, middle.next_offset, middle.total) == (
        'line 100000\nline 100001\nline 100002\n',
        100_000,
        100_003,
        _LINES,
    )
    assert (last.text, last.next_offset, last.truncated) == (f'line {_LINES}\n', None, False)
    assert (after.text, after.offset, after.next_offset, after.total) == ('', _LINES + 5, None, _LINES)
    assert (capped.text, capped.next_offset, capped.truncated) == ('line 1\nline 2\nline 3\nline 4\n', 5, True)
    assert (handler.scheme, handler.spec.backing, handler.spec.selectors, handler.spec.immutable) == (
        'artifact',
        'virtual',
        'lines',
        True,
    )
    assert 'artifact' in handler.get_prompt_doc()


async def test_a_line_longer_than_the_output_limit_is_cut(tmp_path: Path) -> None:
    store, handler = _create_handler(tmp_path)
    context = read_context()
    artifact = await store.write_artifact(context.run.conversation_id, f'{"x" * 50}\nshort\n')

    resource = await handler.resolve(artifact.address, ResourceRequest(), ResourceLimits(output_chars=20), context)

    assert (resource.text, resource.offset, resource.next_offset, resource.truncated) == ('x' * 20, 1, 2, True)


@pytest.mark.parametrize('address', ['artifact://0123456789abcdef', 'artifact://not-an-id'])
async def test_an_unknown_or_malformed_address_is_not_found(tmp_path: Path, address: str) -> None:
    _, handler = _create_handler(tmp_path)

    with pytest.raises(ResourceReadError, match='in this conversation') as error:
        await handler.resolve(address, ResourceRequest(), ResourceLimits(), read_context())

    assert error.value.kind == 'not_found'


async def test_another_conversation_cannot_read_an_artifact(tmp_path: Path) -> None:
    store, handler = _create_handler(tmp_path)
    artifact = await store.write_artifact(ConversationId.new(), 'secret\n')

    with pytest.raises(ResourceReadError) as error:
        await handler.resolve(artifact.address, ResourceRequest(), ResourceLimits(), read_context())

    assert error.value.kind == 'not_found'


async def test_an_artifact_removed_after_the_lookup_is_not_found(tmp_path: Path, mocker: MockerFixture) -> None:
    store, handler = _create_handler(tmp_path)
    missing = Artifact(id='0123456789abcdef', address='artifact://0123456789abcdef', path=tmp_path / 'gone.txt')
    mocker.patch.object(store, 'find_artifact', return_value=missing)

    with pytest.raises(ResourceReadError, match='expired') as error:
        await handler.resolve(missing.address, ResourceRequest(), ResourceLimits(), read_context())

    assert error.value.kind == 'not_found'
