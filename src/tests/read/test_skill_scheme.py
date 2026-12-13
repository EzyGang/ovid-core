import os
from pathlib import Path

import pytest

from ovid_core.read import ResourceLimits, ResourceReadError, ResourceRequest
from ovid_core.skills import SkillLibraryConfig, SkillsCapability, SkillSchemeHandler
from tests.support.resource_consumer import read_context


SKILL = '---\nname: {name}\ndescription: The {name} skill.\n---\nUse {name}.\n'


def _create_library(root: Path, *names: str) -> Path:
    for name in names:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / 'SKILL.md').write_text(SKILL.format(name=name))

    return root


def _create_symlink(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip('This OS does not let the test process create symbolic links')


async def _read(handler: SkillSchemeHandler, url: str) -> str:
    return (await handler.resolve(url, ResourceRequest(), ResourceLimits(), read_context())).text


async def test_skill_url_returns_the_skill_text_with_a_sorted_list_of_the_other_files(tmp_path: Path) -> None:
    first = _create_library(tmp_path / 'first', 'demo')
    second = _create_library(tmp_path / 'second', 'demo', 'other')
    folder = first / 'demo'
    (folder / 'references').mkdir()
    for path in ('notes.txt', 'references/guide.md', 'a.md'):
        (folder / path).write_text(path)
    capability = SkillsCapability[None](id='skills', config=SkillLibraryConfig(directories=(first, second)))
    handler = capability.contributions.resource_schemes[0]
    assert isinstance(handler, SkillSchemeHandler)

    skill = await handler.resolve('skill://demo', ResourceRequest(), ResourceLimits(), read_context())
    notes = await handler.resolve('skill://demo/notes.txt', ResourceRequest(), ResourceLimits(), read_context())

    assert (skill.text, skill.content_type) == (
        f'{SKILL.format(name="demo")}\n'
        'Other files in this skill folder. Read one with `skill://demo/<path>`:\n'
        '- a.md\n- notes.txt\n- references/guide.md\n',
        'text/markdown',
    )
    assert (notes.text, notes.content_type) == ('notes.txt', 'text/plain')
    assert await _read(handler, 'skill://other') == SKILL.format(name='other')
    assert (handler.scheme, handler.spec.backing, handler.spec.immutable) == ('skill', 'virtual', True)
    assert handler.get_prompt_doc().startswith(
        'reads the `SKILL.md` file of the Agent Skill `<name>` and lists the other'
    )
    assert capability.build_descriptor(source='caller').resource_schemes == ('skill',)


async def test_skill_file_list_stops_at_the_cap(tmp_path: Path) -> None:
    library = _create_library(tmp_path, 'demo')
    (library / 'demo' / 'SKILL.md').write_text('Body')
    for index in range(52):
        (library / 'demo' / f'f{index:02}.txt').write_text('x')
    handler = SkillSchemeHandler(SkillLibraryConfig(directories=(library,)))

    lines = (await _read(handler, 'skill://demo')).splitlines()

    assert lines[:4] == [
        'Body',
        '',
        'Other files in this skill folder. Read one with `skill://demo/<path>`:',
        '- f00.txt',
    ]
    assert lines[4:] == [*(f'- f{index:02}.txt' for index in range(1, 50)), 'The folder has more than 50 other files.']


async def test_symlinks_and_absolute_paths_out_of_the_skill_folder_are_denied_and_not_listed(tmp_path: Path) -> None:
    library = _create_library(tmp_path / 'library', 'demo', 'other')
    secret = tmp_path / 'secret.txt'
    secret.write_text('secret')
    handler = SkillSchemeHandler(SkillLibraryConfig(directories=(library,)))
    escapes = ['skill://demo/../other/SKILL.md', f'skill://demo/{secret.as_posix()}']

    for url in escapes:
        with pytest.raises(ResourceReadError) as raised:
            await _read(handler, url)
        assert raised.value.kind == 'denied'
    _create_symlink(library / 'demo' / 'leak.txt', secret)
    with pytest.raises(ResourceReadError) as leaked:
        await _read(handler, 'skill://demo/leak.txt')
    assert leaked.value.kind == 'denied'
    assert await _read(handler, 'skill://demo') == SKILL.format(name='demo')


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
    library = _create_library(tmp_path, 'demo', 'other')
    (library / 'demo' / 'assets').mkdir()
    (library / 'demo' / 'data.bin').write_bytes(b'\xff\xfe')
    handler = SkillSchemeHandler(SkillLibraryConfig(directories=(library,), include=include, exclude=exclude))

    with pytest.raises(ResourceReadError) as raised:
        await _read(handler, url)

    assert raised.value.kind == kind
    assert await _read(handler, 'skill://demo' if include else 'skill://other')
