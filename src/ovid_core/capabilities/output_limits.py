import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from pydantic import PositiveInt

from ovid_core.artifacts.models import ArtifactStore
from ovid_core.artifacts.scheme import ArtifactSchemeHandler
from ovid_core.capabilities.base import BaseCapability, CapabilityContributions
from ovid_core.models import BaseModel
from ovid_core.runtime.identifiers import ConversationId
from ovid_core.tools.models import ToolResult


class OutputLimitBand(BaseModel):
    over: PositiveInt
    action: Literal['truncate', 'spill']
    preview_chars: PositiveInt = 2_000


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolOutputLimitsCapability[Deps](BaseCapability[Deps]):
    """The size counts only the model-visible content. Tool metadata and files are not counted and stay unchanged.

    The capability gives the `artifact://` scheme. The model can read it only when the agent also has `ReadCapability`.
    """

    id: str = field(default='tool_output_limits', init=False)
    defer_loading: bool = field(default=False, init=False)
    bands: tuple[OutputLimitBand, ...]
    per_tool: Mapping[str, tuple[OutputLimitBand, ...]] = MappingProxyType({})
    artifacts: ArtifactStore
    contributions: CapabilityContributions[Deps] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        contributions = CapabilityContributions[Deps](resource_schemes=(ArtifactSchemeHandler(self.artifacts),))
        object.__setattr__(self, 'contributions', contributions)

    async def limit_result(
        self, conversation_id: ConversationId, tool_name: str, result: ToolResult
    ) -> ToolResult | None:
        """Return the reduced result, or `None` when no band applies.

        A `read` of an artifact is never reduced, because a reduced page would point the model to a new artifact.
        """
        if result.metadata.get('scheme') == 'artifact':
            return None

        content = result.content
        text = content if isinstance(content, str) else json.dumps(content, indent=2, ensure_ascii=False)
        bands = sorted(self.per_tool.get(tool_name, self.bands), key=lambda band: band.over, reverse=True)
        band = next((band for band in bands if len(text) >= band.over), None)
        if band is None:
            return None

        reduced = _cut_middle(text, band.over)
        if band.action == 'spill':
            try:
                artifact = await self.artifacts.write_artifact(conversation_id, text)
            except OSError:
                pass
            else:
                lines = text.count('\n') + (not text.endswith('\n'))
                reduced = '\n'.join(
                    (
                        f'[The tool output has {len(text):,} characters in {lines:,} lines, which is too long.',
                        f'Ovid saved the full output as {artifact.address}.',
                        f"Read a window of it with read(path='{artifact.address}', offset=1, limit=200).]",
                        _cut_middle(text, band.preview_chars),
                    )
                )

        return result.model_copy(update={'content': reduced})


def _cut_middle(text: str, keep: int) -> str:
    if len(text) <= keep:
        return text

    head = keep // 2

    return f'{text[:head]}\n[... {len(text) - keep:,} characters omitted ...]\n{text[len(text) - keep + head :]}'
