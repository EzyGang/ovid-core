from dataclasses import dataclass
from pathlib import Path

import pytest

from ovid_core.permissions import ApprovalMode, PermissionPolicy
from ovid_core.read import ReadCapability, ResourceSpec
from ovid_core.runtime import DeferredRunResult
from ovid_core.testing import ScriptedModel
from ovid_core.tools import CallAccess
from tests.permissions.permission_agents import build_agent
from tests.support.permission_consumer import read_files
from tests.support.resource_consumer import FakeFiles, FakeScheme, HandlerCapability


@dataclass(frozen=True, slots=True)
class DescribedFiles(FakeFiles):
    def describe_access(self, url: str) -> CallAccess:
        return read_files(url)


@pytest.mark.parametrize(
    ('files', 'mode', 'asked'),
    (
        (FakeFiles, 'ask', {'remote', 'file', 'secret'}),
        (FakeFiles, 'write', {'file', 'secret'}),
        (DescribedFiles, 'ask', {'remote', 'secret'}),
        (DescribedFiles, 'write', {'secret'}),
    ),
)
async def test_a_read_asks_for_a_remote_scheme_an_undescribed_file_and_a_restricted_folder(
    tmp_path: Path, files: type[FakeFiles], mode: ApprovalMode, asked: set[str]
) -> None:
    schemes = (
        files({'a.txt': b'text', 'secret/a.txt': b'text'}),
        FakeScheme('docs', 'docs'),
        FakeScheme('pages', 'page', spec=ResourceSpec(backing='remote')),
    )
    paths = {
        'local': 'docs://a',
        'remote': 'page://a',
        'unknown': 'nope://a',
        'file': 'a.txt',
        'secret': 'secret/a.txt',
    }
    model = ScriptedModel([('read', {'path': path}, name) for name, path in paths.items()], 'Done.')
    policy = PermissionPolicy(workspace=tmp_path, mode=mode, restricted_folders=('secret',))
    capabilities = (ReadCapability(), HandlerCapability(schemes=schemes))
    agent = await build_agent(model, permissions=policy, capabilities=capabilities)

    result = await agent.run('Read.', deps=None)

    assert isinstance(result, DeferredRunResult)
    calls = {call.tool_call_id: call for call in result.requests.calls}
    assert set(calls) == asked
    if 'remote' in calls:
        assert calls['remote'].metadata == {'scheme': 'page', 'url': 'page://a'}
