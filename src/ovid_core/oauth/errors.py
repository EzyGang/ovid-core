from dataclasses import dataclass

from ovid_core.errors import AuthenticationError, ErrorCode


@dataclass(frozen=True, slots=True)
class OAuthErrors:
    label: str
    error_type: type[AuthenticationError]
    rejected_type: type[AuthenticationError]

    def __call__(self, message: str) -> AuthenticationError:
        return self.error_type(f'{self.label} {message}')

    def build_rejected_error(self, message: str) -> AuthenticationError:
        return self.rejected_type(f'{self.label} {message}')

    def build_refresh_error(self, status_code: int | None = None) -> AuthenticationError:
        detail = '' if status_code is None else f' with status {status_code}'
        error = self(f'token refresh failed{detail}')
        if status_code is None or is_unavailable_status(status_code):
            error.code = ErrorCode.PROVIDER_UNAVAILABLE

        return error


def is_unavailable_status(status_code: int) -> bool:
    """Treat a redirect as an outage too, because a captive portal answers in place of the provider."""
    return status_code in {408, 429} or not 400 <= status_code < 500


class LoginEndedError(Exception):
    def __init__(self, error: AuthenticationError) -> None:
        super().__init__(str(error))
        self.error = error
