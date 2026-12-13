from dataclasses import dataclass

from ovid_core.errors import AuthenticationError


@dataclass(frozen=True, slots=True)
class OAuthErrors:
    """Build the errors of one OAuth provider, with the provider label as the message prefix."""

    label: str
    error_type: type[AuthenticationError]
    rejected_type: type[AuthenticationError]

    def __call__(self, message: str) -> AuthenticationError:
        return self.error_type(f'{self.label} {message}')

    def build_rejected_error(self, message: str) -> AuthenticationError:
        return self.rejected_type(f'{self.label} {message}')


class LoginEndedError(Exception):
    """Report a refresh answer that ends the login, so the stored tokens are no longer usable."""

    def __init__(self, error: AuthenticationError) -> None:
        super().__init__(str(error))
        self.error = error
