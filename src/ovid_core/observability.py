from typing import Literal

from ovid_core.models import BaseModel


class ObservabilityConfig(BaseModel):
    enabled: bool | Literal['auto'] = 'auto'
    include_content: bool = False
    stream_thinking: bool = True
    attributes: dict[str, str] = {}
