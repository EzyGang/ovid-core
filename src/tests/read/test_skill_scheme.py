from pathlib import Path

import pytest

from ovid_core.read import ResourceReadError, ResourceRequest
from ovid_core.skills import SkillLibraryConfig, SkillsCapability, SkillSchemeHandler
from tests.support.resource_consumer import read_context


SKILL = '---\nname: {name}\ndescription: The {name} skill.\n---\nUse {name}.\n'


def _library(root: Path, *names: str) -> Path:
    for name in names:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / 'SKILL.md').write_text(SKILL.format(name=name))

    return root


async def _read(handler: SkillSchemeHandler, url: str) -> str:
    return (await handler.resolve(url, ResourceRequest(), read_context())).text


async def test_skill_url_returns_the_skill_text_and_files_in_its_folder(tmp_path: Path) -> None:
    first = _library(tmp_path / 'first', 'demo')
    second = _library(tmp_path / 'second', 'demo', 'other')
    (first / 'demo' / 'notes.txt').write_text('notes')
    capability = SkillsCapability[None](id='skills', config=SkillLibraryConfig(directories=(first, second)))
    handler = capability.contributions.resource_schemes[0]
    assert isinstance(handler, SkillSchemeHandler)

    skill = await handler.resolve('skill://demo', ResourceRequest(), read_context())
    notes = await handler.resolve('skill://demo/notes.txt', ResourceRequest(), read_context())

    assert (skill.text, skill.content_type) == (SKILL.format(name='demo'), 'text/markdown')
    assert (notes.text, notes.content_type) == ('notes', 'text/plain')
    assert await _read(handler, 'skill://other') == SKILL.format(name='other')
    assert (handler.scheme, handler.spec.backing, handler.spec.immutable) == ('skill', 'virtual', True)
    assert handler.prompt_doc().startswith('reads the `SKILL.md` file')
    assert capability.descriptor(source='caller').resource_schemes == ('skill',)


async def test_skill_path_outside_the_skill_folder_is_denied(tmp_path: Path) -> None:
    library = _library(tmp_path / 'library', 'demo', 'other')
    handler = SkillSchemeHandler(SkillLibraryConfig(directories=(library,)))

    with pytest.raises(ResourceReadError) as raised:
        await _read(handler, 'skill://demo/../other/SKILL.md')

    assert raised.value.kind == 'denied'


@pytest.mark.parametrize(
    ('include', 'exclude', 'url', 'kind'),
    [
        (('demo',), None, 'skill://other', 'not_found'),
        (None, ('demo',), 'skill://demo', 'not_found'),
        (None, None, 'skill://..', 'not_found'),
        (None, None, 'skill://missing', 'not_found'),
        (None, None, 'skill://demo/absent.md', 'not_found'),
        (None, None, 'skill://demo/assets', 'not_found'),
        (None, None, 'skill://demo/data.bin', 'unsupported'),
    ],
)
async def test_skill_selection_and_file_errors(
    tmp_path: Path,
    include: tuple[str, ...] | None,
    exclude: tuple[str, ...] | None,
    url: str,
    kind: str,
) -> None:
    library = _library(tmp_path, 'demo', 'other')
    (library / 'demo' / 'assets').mkdir()
    (library / 'demo' / 'data.bin').write_bytes(b'\xff\xfe')
    handler = SkillSchemeHandler(SkillLibraryConfig(directories=(library,), include=include, exclude=exclude))

    with pytest.raises(ResourceReadError) as raised:
        await _read(handler, url)

    assert raised.value.kind == kind
    assert await _read(handler, 'skill://demo' if include else 'skill://other')
