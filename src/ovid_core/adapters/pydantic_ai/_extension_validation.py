from collections.abc import Sequence
from typing import Any

from ovid_core.capabilities.base import BaseCapability
from ovid_core.errors import ExtensionCollisionError
from ovid_core.tools.base import BaseTool, BaseToolset


def validate_extension_ids[Deps](
    capabilities: Sequence[BaseCapability[Deps]],
    direct_toolsets: Sequence[BaseToolset[Deps]],
    direct_tools: Sequence[BaseTool[Deps, Any, Any]],
) -> None:
    capability_ids: set[str] = set()
    tool_owners: dict[str, str] = {}
    toolset_owners: dict[str, str] = {}

    for capability in capabilities:
        if not capability.id:
            raise ExtensionCollisionError('Capability IDs must not be empty')
        if capability.id in capability_ids:
            raise ExtensionCollisionError(f'Duplicate capability ID: {capability.id!r}')
        capability_ids.add(capability.id)

        owner = f'capability {capability.id!r}'
        for tool in capability.contributions.tools:
            _add_owned(tool.id, owner, tool_owners, 'tool')
        for toolset in capability.contributions.toolsets:
            _add_owned(toolset.id, owner, toolset_owners, 'toolset')

    for tool in direct_tools:
        _add_owned(tool.id, 'the agent definition', tool_owners, 'tool')
    for toolset in direct_toolsets:
        _add_owned(toolset.id, f'toolset {toolset.id!r}', toolset_owners, 'toolset')


def _add_owned(value: str, owner: str, owners: dict[str, str], kind: str) -> None:
    if not value:
        raise ExtensionCollisionError(f'{kind.capitalize()} IDs must not be empty')
    if value in owners:
        raise ExtensionCollisionError(f'Duplicate {kind} ID {value!r} from {owners[value]} and {owner}')

    owners[value] = owner
