from collections.abc import Sequence

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai_harness.tool_output_limits import Band, LocalFileOverflowStore, Spill, ToolOutputLimits, Truncate

from ovid_core.capabilities.output_limits import OutputLimitBand, ToolOutputLimitsCapability


def adapt_tool_output_limits_capability[Deps](source: ToolOutputLimitsCapability[Deps]) -> AbstractCapability[Deps]:
    return ToolOutputLimits[Deps](
        bands=_get_bands(source.bands),
        per_tool={name: _get_bands(bands) for name, bands in source.per_tool.items()},
        store=LocalFileOverflowStore(base_dir=source.spill_dir, cleanup_after=source.cleanup_after),
        id=source.id,
        description=source.description,
    )


def _get_bands(bands: Sequence[OutputLimitBand]) -> list[Band]:
    return [
        Band(over=band.over, action=Spill(then=Truncate()) if band.action == 'spill' else Truncate()) for band in bands
    ]
