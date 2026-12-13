from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import PositiveInt

from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.models import BaseModel


class OutputLimitBand(BaseModel):
    over: PositiveInt
    action: Literal['truncate', 'spill']


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolOutputLimitsCapability[Deps](BaseCapability[Deps]):
    """The size counts only the model-visible content. Tool metadata and files are not counted and stay unchanged."""

    id: str = field(default='tool_output_limits', init=False)
    defer_loading: bool = field(default=False, init=False)
    bands: tuple[OutputLimitBand, ...]
    per_tool: Mapping[str, tuple[OutputLimitBand, ...]] = MappingProxyType({})
    spill_dir: Path
    cleanup_after: timedelta | None = None
    contributions: CapabilityContributions[Deps] = field(default=CapabilityContributions(), init=False, repr=False)
