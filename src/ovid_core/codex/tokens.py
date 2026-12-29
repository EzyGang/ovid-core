from collections.abc import Mapping
from typing import Protocol

from ovid_core.codex._jwt import decode_jwt_claims
from ovid_core.codex.models import CodexTokens
from ovid_core.errors import CodexAuthError
from ovid_core.oauth import KeyringTokenStore, MemoryTokenStore, TokenStore
from ovid_core.oauth.errors import OAuthErrors


CODEX_ERRORS = OAuthErrors(label='Codex', error_type=CodexAuthError, rejected_type=CodexAuthError)
_AUTH_CLAIM = 'https://api.openai.com/auth'


class CodexTokenStore(TokenStore[CodexTokens], Protocol):
    pass


class MemoryCodexTokenStore(MemoryTokenStore[CodexTokens]):
    pass


class KeyringCodexTokenStore(KeyringTokenStore[CodexTokens]):
    def __init__(self, *, service: str = 'ovid-core.codex', account: str = 'default') -> None:
        super().__init__(token_type=CodexTokens, service=service, account=account, errors=CODEX_ERRORS)


def get_codex_account_id(tokens: CodexTokens) -> str:
    claims = decode_jwt_claims(tokens.id_token)
    auth = claims.get(_AUTH_CLAIM)
    if not isinstance(auth, Mapping):
        raise CodexAuthError('Codex identity token does not contain an account')

    account_id = auth.get('chatgpt_account_id')
    if not isinstance(account_id, str) or not account_id:
        raise CodexAuthError('Codex identity token does not contain an account')

    return account_id
