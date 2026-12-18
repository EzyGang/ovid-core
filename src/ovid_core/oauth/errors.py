from dataclasses import dataclass

from ovid_core.errors import AuthenticationError


@dataclass(frozen=True, slots=True)
class OAuthErrors:
    label: str
    error_type: type[AuthenticationError]
    rejected_type: type[AuthenticationError]

    def __call__(self, message: str) -> AuthenticationError:
        return self.error_type(f'{self.label} {message}')

    def build_rejected_error(self, message: str) -> AuthenticationError:
        return self.rejected_type(f'{self.label} {message}')


class LoginEndedError(Exception):
    def __init__(self, error: AuthenticationError) -> None:
        super().__init__(str(error))
        self.error = error
