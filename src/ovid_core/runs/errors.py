from ovid_core.errors import ErrorCode, TransportError
from ovid_core.runtime.identifiers import RunId


class _DuplicateRequestError(TransportError):
    code = ErrorCode.DUPLICATE_REQUEST

    def __init__(self, run_id: RunId, *, resumable: bool) -> None:
        message = 'Client request ID was already used'
        super().__init__(f'{message} by a run that did not finish. Send a resume request.' if resumable else message)
        self.run_id = run_id
