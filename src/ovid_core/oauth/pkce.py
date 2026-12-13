import base64
import hashlib
import secrets
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PkceSecrets:
    """Hold the OAuth `state` and the PKCE verifier of one login.

    The `state` is a separate random value and never the verifier.
    """

    state: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    code_verifier: str = field(default_factory=lambda: secrets.token_urlsafe(64), repr=False)

    @property
    def code_challenge(self) -> str:
        digest = hashlib.sha256(self.code_verifier.encode()).digest()
        return base64.urlsafe_b64encode(digest).decode().rstrip('=')

    def matches_state(self, state: str | None) -> bool:
        return state is not None and secrets.compare_digest(state, self.state)
