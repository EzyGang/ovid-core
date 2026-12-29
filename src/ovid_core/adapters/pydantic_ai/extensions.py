from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.toolsets import AbstractToolset

from ovid_core.adapters.pydantic_ai._tool_collisions import _combine_toolsets
from ovid_core.adapters.pydantic_ai.integrations import adapt_integration_capability
from ovid_core.adapters.pydantic_ai.tools import PydanticAICapabilityAdapter, PydanticAIToolsetAdapter, _StaticToolset
from ovid_core.capabilities.base import BaseCapability
from ovid_core.errors import ExtensionCollisionError
from ovid_core.policy import AgentRetryPolicy
from ovid_core.redaction import SecretRedactor
from ovid_core.tools.base import BaseTool, BaseToolset
from ovid_core.tools.models import ToolApproval


@dataclass(frozen=True, slots=True)
class PydanticAIExtensions[Deps]:
    capabilities: tuple[AbstractCapability[Deps], ...]
    toolsets: tuple[AbstractToolset[Deps], ...]


def adapt_agent_extensions[Deps](
    capabilities: Sequence[BaseCapability[Deps]],
    toolsets: Sequence[BaseToolset[Deps]],
    *,
    tools: Sequence[BaseTool[Deps, Any, Any]] = (),
    tool_approval: ToolApproval | None = None,
    has_permissions: bool = False,
    retries: AgentRetryPolicy = AgentRetryPolicy(),
    redactor: SecretRedactor = SecretRedactor(),
    context_window: int | None = None,
) -> PydanticAIExtensions[Deps]:
    """`context_window` is the window of the resolved model, also when the model itself does not know it."""
    _validate_extension_ids(capabilities, toolsets, tools)
    adapted_capabilities = tuple(_adapt_capability(capability, redactor, context_window) for capability in capabilities)
    adapted_toolsets = [
        PydanticAIToolsetAdapter(
            source=source,
            tool_approval=tool_approval,
            has_permissions=has_permissions,
            capability_id=capability.id,
            deferred_capability_id=capability.id if capability.defer_loading else None,
            retries=retries,
            redactor=redactor,
        )
        for capability in capabilities
        for source in _get_capability_toolsets(capability)
    ]
    adapted_toolsets.extend(
        PydanticAIToolsetAdapter(
            source=source,
            tool_approval=tool_approval,
            has_permissions=has_permissions,
            retries=retries,
            redactor=redactor,
        )
        for source in (*((_StaticToolset(id='agent_definition', tools=tools),) if tools else ()), *toolsets)
    )
    combined = _combine_toolsets(tuple(adapted_toolsets))

    return PydanticAIExtensions(
        capabilities=adapted_capabilities,
        toolsets=(combined,) if combined is not None else (),
    )


def _adapt_capability[Deps](
    capability: BaseCapability[Deps], redactor: SecretRedactor, context_window: int | None
) -> AbstractCapability[Deps]:
    integration = adapt_integration_capability(capability, redactor=redactor, context_window=context_window)
    if integration is not None:
        return integration

    return PydanticAICapabilityAdapter(capability)


def _get_capability_toolsets[Deps](capability: BaseCapability[Deps]) -> tuple[BaseToolset[Deps], ...]:
    contributions = capability.contributions
    if not contributions.tools:
        return contributions.toolsets

    return (_StaticToolset(id=capability.id, tools=contributions.tools), *contributions.toolsets)


def _validate_extension_ids[Deps](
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
