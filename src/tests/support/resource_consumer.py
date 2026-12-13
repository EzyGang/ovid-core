from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from pydantic_ai.models.test import TestModel

from ovid_core.agents import AgentDefinition, AgentFactory, PreparedAgentDefinition
from ovid_core.capabilities import BaseCapability, CapabilityContributions
from ovid_core.config import OvidConfig
from ovid_core.read import (
    FormatHandler,
    ReadCapability,
    Resource,
    ResourceLimits,
    ResourceRequest,
    ResourceSource,
    ResourceSpec,
    SchemeHandler,
)
from ovid_core.routing.models import ModelRef
from ovid_core.runtime.context import RunContext
from ovid_core.runtime.identifiers import ConversationId, RunId
from ovid_core.tools import BaseTool, ToolExecutionContext, ToolResult
from tests.support.agent_helpers import RuntimeFactory


@dataclass(frozen=True, slots=True)
class FakeScheme:
    """Return one fixed resource for every URL, or raise `error`."""

    id: str
    scheme: str
    resource: Resource = Resource(text='scheme text')
    spec: ResourceSpec = ResourceSpec(backing='virtual')
    doc: str | None = None
    error: Exception | None = None
    calls: list[tuple[str, ResourceRequest]] = field(default_factory=list)

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        del limits, context
        self.calls.append((url, request))
        if self.error is not None:
            raise self.error

        return self.resource

    def get_prompt_doc(self) -> str | None:
        return self.doc


class CountingStream:
    """Read bytes lazily, and count the bytes that the readers take."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bytes_read = 0

    async def read_head(self, size: int) -> bytes:
        self.bytes_read += min(size, len(self.data))
        return self.data[:size]

    async def read(self) -> bytes:
        self.bytes_read += len(self.data)
        return self.data


@dataclass(frozen=True, slots=True)
class FakeFiles:
    """Serve a fixed map of local paths as text, and as bytes for a format handler."""

    files: Mapping[str, bytes]
    id: str = 'files'
    scheme: str = 'file'
    spec: ResourceSpec = ResourceSpec(backing='file', selectors='lines')
    resolved: list[tuple[str, ResourceRequest]] = field(default_factory=list)
    streams: dict[str, CountingStream] = field(default_factory=dict)

    async def resolve(
        self, url: str, request: ResourceRequest, limits: ResourceLimits, context: ToolExecutionContext[Any]
    ) -> Resource:
        del limits, context
        self.resolved.append((url, request))
        return Resource(text=self.files[url].decode())

    async def open_source(self, url: str, limits: ResourceLimits, context: ToolExecutionContext[Any]) -> ResourceSource:
        del limits, context
        stream = self.streams[url] = CountingStream(self.files[url])
        return ResourceSource(name=url, size=len(stream.data), data=stream)

    def get_prompt_doc(self) -> str | None:
        return None


@dataclass(frozen=True, slots=True)
class FakePages:
    """Detect a `%PDF-` head, render form-feed separated pages, and keep the window within `limits.pages`."""

    id: str = 'pages'
    media_types: tuple[str, ...] = ('application/pdf',)
    extensions: tuple[str, ...] = ('.pdf',)
    operations: tuple[str, ...] = ('outline',)
    sniff_bytes: int = 5
    calls: list[ResourceSource] = field(default_factory=list)
    heads: list[bytes] = field(default_factory=list)

    def matches(self, head: bytes) -> bool:
        self.heads.append(head)
        return head.startswith(b'%PDF-')

    async def render(
        self,
        source: ResourceSource,
        request: ResourceRequest,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource:
        del context
        self.calls.append(source)
        pages = (await source.read()).decode().removeprefix('%PDF-').split('\f')
        start = request.offset or 1
        window = pages[start - 1 : start - 1 + min(request.limit or limits.pages, limits.pages)]
        end = start - 1 + len(window)
        more = end < len(pages)
        return Resource(
            text='\n'.join(window),
            offset=start,
            total=len(pages),
            next_offset=end + 1 if more else None,
            truncated=more,
        )


@dataclass(frozen=True, slots=True)
class FakeSheet:
    """Render comma separated rows, and keep the window within `limits.rows` and `limits.columns`. It does not sniff."""

    id: str = 'sheet'
    media_types: tuple[str, ...] = ('text/csv',)
    extensions: tuple[str, ...] = ('.csv',)
    operations: tuple[str, ...] = ()
    sniff_bytes: int = 0
    heads: list[bytes] = field(default_factory=list)

    def matches(self, head: bytes) -> bool:
        self.heads.append(head)
        return True

    async def render(
        self,
        source: ResourceSource,
        request: ResourceRequest,
        limits: ResourceLimits,
        context: ToolExecutionContext[Any],
    ) -> Resource:
        del context
        rows = [row.split(',') for row in (await source.read()).decode().splitlines()]
        start = request.offset or 1
        window = rows[start - 1 : start - 1 + limits.rows]
        end = start - 1 + len(window)
        cut = end < len(rows) or any(len(row) > limits.columns for row in window)
        return Resource(
            text='\n'.join(','.join(row[: limits.columns]) for row in window),
            offset=start,
            total=len(rows),
            next_offset=end + 1 if end < len(rows) else None,
            truncated=cut,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class HandlerCapability(BaseCapability[None]):
    id: str = 'handlers'
    schemes: tuple[SchemeHandler, ...] = ()
    formats: tuple[FormatHandler, ...] = ()
    contributions: CapabilityContributions[None] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[None](resource_schemes=self.schemes, content_formats=self.formats)
        object.__setattr__(self, 'contributions', contributions)


def read_context(*, approved: bool = False, inactive: frozenset[str] = frozenset()) -> ToolExecutionContext[None]:
    run = RunContext(
        deps=None, run_id=RunId.new(), conversation_id=ConversationId.new(), inactive_capabilities=inactive
    )
    return ToolExecutionContext(run=run, tool_call_id='read-1', approved=approved)


def read_factory(
    *,
    schemes: tuple[SchemeHandler, ...] = (),
    formats: tuple[FormatHandler, ...] = (),
) -> AgentFactory:
    config = OvidConfig.model_validate({'models': {'primary': {'provider': 'test', 'model': 'primary'}}})
    return AgentFactory(
        config=config,
        model_factory=RuntimeFactory({'primary': TestModel()}),
        resource_schemes=schemes,
        content_formats=formats,
    )


def read_definition(
    *capabilities: BaseCapability[None],
    limits: ResourceLimits = ResourceLimits(),
    resource_schemes: tuple[SchemeHandler, ...] = (),
    resource_prefer: Mapping[str, str] = MappingProxyType({}),
) -> AgentDefinition[None, str]:
    return AgentDefinition[None, str](
        model=ModelRef(name='primary'),
        deps_type=type(None),
        output_type=str,
        capabilities=(*capabilities, ReadCapability[None](limits=limits)),
        resource_schemes=resource_schemes,
        resource_prefer=resource_prefer,
    )


def get_mounted_read(prepared: PreparedAgentDefinition[None, str]) -> ReadCapability[None]:
    return next(capability for capability in prepared.definition.capabilities if isinstance(capability, ReadCapability))


async def read_tool(
    *capabilities: BaseCapability[None],
    factory: AgentFactory | None = None,
    limits: ResourceLimits = ResourceLimits(),
    resource_schemes: tuple[SchemeHandler, ...] = (),
    resource_prefer: Mapping[str, str] = MappingProxyType({}),
) -> BaseTool[None, Any, ToolResult]:
    definition = read_definition(
        *capabilities, limits=limits, resource_schemes=resource_schemes, resource_prefer=resource_prefer
    )
    prepared = await (factory or read_factory()).prepare(definition)
    return get_mounted_read(prepared).contributions.tools[0]
