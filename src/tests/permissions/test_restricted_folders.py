import json
import os
import sys
from pathlib import Path

import pytest
from pydantic import JsonValue
from pytest_mock import MockerFixture

from ovid_core.permissions.folders import RestrictedFolders
from ovid_core.tools import CallAccess, ResourceAccess
from tests.support.permission_consumer import UNKNOWN, read_files, run_command, search_folders, write_files


@pytest.mark.parametrize(
    ('build', 'path', 'expected'),
    (
        (write_files, '{outside}/foobar/a.txt', None),
        (write_files, '{outside}/foo/a.txt', 'foo'),
        (write_files, '{outside}/FOO/a.txt', 'foo'),
        (write_files, 'secret/a.txt', 'secret'),
        (read_files, 'link/a.txt', 'foo'),
        (read_files, 'secret\0/a.txt', None),
        (read_files, '{home}/vault/a.png', 'vault'),
        (read_files, '~/vault/a.png', 'vault'),
        (search_folders, '.', 'secret'),
        (search_folders, 'src', None),
        (search_folders, 'secret/sub', 'secret'),
        (search_folders, '{outside}', 'foo'),
    ),
)
def test_a_call_reaches_a_restricted_folder_by_a_resolved_path_or_a_search_around_it(
    tmp_path: Path, mocker: MockerFixture, build: type, path: str, expected: str | None
) -> None:
    root = tmp_path.resolve()
    workspace, outside, home = root / 'workspace', root / 'outside', root / 'home'
    (outside / 'foo').mkdir(parents=True)
    workspace.mkdir()
    (workspace / 'link').symlink_to(outside / 'foo')
    mocker.patch.dict(os.environ, {'HOME': str(home), 'USERPROFILE': str(home)})
    folders = RestrictedFolders((f'{outside}/foo', 'secret', '~/vault'), workspace=workspace)
    names = {'foo': outside / 'foo', 'secret': workspace / 'secret', 'vault': home / 'vault'}

    found = folders.find(build(path.format(outside=outside, home=home)), {})

    assert found == (None if expected is None else str(names[expected]))


@pytest.mark.parametrize(
    ('access', 'reached'),
    (
        (run_command('ls', folder='secret/sub'), True),
        (run_command('cat', paths=('secret/key',)), True),
        (run_command('cat', paths=('notes.txt',)), False),
        (run_command('grep -r x .', paths=('.',)), False),
        (run_command('grep -r x .', paths=('.',), searched=('.',)), True),
        (run_command('grep -r x docs', searched=('docs',)), False),
        (
            CallAccess(
                complete=True, resources=(ResourceAccess(scheme='file', url='file://{root}tmp/../{folder}/secret'),)
            ),
            True,
        ),
        (CallAccess(complete=True, resources=(ResourceAccess(scheme='https', url='https://x.test/secret'),)), False),
    ),
)
def test_a_command_and_a_resource_reach_a_restricted_folder(tmp_path: Path, access: CallAccess, reached: bool) -> None:
    workspace = tmp_path.resolve()
    root = f'/{workspace.anchor.strip("/\\")}/'.replace('//', '/')
    folder = workspace.relative_to(workspace.anchor).as_posix()
    filled = CallAccess.model_validate_json(
        access.model_dump_json().replace('{root}', root).replace('{folder}', folder)
    )

    found = RestrictedFolders(('secret',), workspace=workspace).find(filled, {'path': 'secret/key'})

    assert found == (str(workspace / 'secret') if reached else None)


@pytest.mark.parametrize(
    ('arguments', 'reached'),
    (
        ({'target': 'secret/key'}, True),
        ({'target': 'secret\\key'}, True),
        ({'target': 'notes.txt; secret/key:3-4'}, True),
        ({'options': {'paths': [1, {'path': 'secret/key'}]}}, True),
        ({'uri': 'file://{workspace}/secret%2Fkey'}, True),
        ({'uri': 'file:///{workspace_url}/secret/key'}, True),
        ({'uri': 'FILE://localhost/{workspace_url}/secret/key'}, True),
        ({'target': 'secret\ud800/key'}, False),
        ({'command': 'cat secret/key', 'secret/key': 'x'}, False),
        ({'url': 'https://x.test/secret', 'count': 3}, False),
        ({'text': 'secret/' * 1_000}, False),
    ),
)
def test_an_unknown_call_reaches_a_restricted_folder_by_each_path_in_its_argument_values(
    tmp_path: Path, arguments: dict[str, JsonValue], reached: bool
) -> None:
    workspace = tmp_path.resolve()
    text = json.dumps(arguments).replace('{workspace}', workspace.as_posix())
    filled: dict[str, JsonValue] = json.loads(text.replace('{workspace_url}', workspace.as_posix().removeprefix('/')))

    found = RestrictedFolders(('secret',), workspace=workspace).find(UNKNOWN, filled)

    assert found == (str(workspace / 'secret') if reached else None)


@pytest.mark.skipif(sys.platform != 'darwin', reason='Only macOS has firmlinks')
def test_a_second_name_of_a_folder_reaches_its_restriction(tmp_path: Path) -> None:
    root = tmp_path.resolve()
    folders = RestrictedFolders((str(root / 'vault'),), workspace=root / 'workspace')

    found = [
        folders.find(access, {})
        for access in (
            write_files(f'/System/Volumes/Data{root}/vault/key.txt'),
            search_folders(f'/System/Volumes/Data{root}'),
        )
    ]

    assert found == [str(root / 'vault')] * 2
