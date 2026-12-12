from typing import Protocol

from ovid_core.claude.models import ClaudeTokens
from ovid_core.errors import ClaudeAuthError, ClaudeLoginRejectedError
from ovid_core.oauth import KeyringTokenStore, MemoryTokenStore, TokenStore
from ovid_core.oauth.errors import OAuthErrors


CLAUDE_ERRORS = OAuthErrors(label='Claude', error_type=ClaudeAuthError, rejected_type=ClaudeLoginRejectedError)


class ClaudeTokenStore(TokenStore[ClaudeTokens], Protocol):
    pass


class MemoryClaudeTokenStore(MemoryTokenStore[ClaudeTokens]):
    pass


class KeyringClaudeTokenStore(KeyringTokenStore[ClaudeTokens]):
    def __init__(self, *, service: str = 'ovid-core.claude', account: str = 'default') -> None:
        super().__init__(token_type=ClaudeTokens, service=service, account=account, errors=CLAUDE_ERRORS)
