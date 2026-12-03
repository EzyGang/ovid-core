from typing import Literal

from ovid_core.errors import OvidCoreError


type ResourceErrorKind = Literal['not_found', 'unsupported', 'damaged', 'encrypted', 'too_large', 'denied']


class ResourceReadError(OvidCoreError):
    """Report an expected read failure. The `read` tool gives it to the model as diagnostic text."""

    def __init__(self, kind: ResourceErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind: ResourceErrorKind = kind
