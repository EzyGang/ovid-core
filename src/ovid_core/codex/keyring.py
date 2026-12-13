from ovid_core.codex.models import CodexTokens
from ovid_core.codex.tokens import CODEX_ERRORS
from ovid_core.oauth import KeyringTokenStore


class KeyringCodexTokenStore(KeyringTokenStore[CodexTokens]):
    def __init__(self, *, service: str = 'ovid-core.codex', account: str = 'default') -> None:
        super().__init__(token_type=CodexTokens, service=service, account=account, errors=CODEX_ERRORS)
