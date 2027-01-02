# Claude subscription

The Claude integration lets a Claude Pro or Max user log in with the Claude account through OAuth with PKCE.
Model requests then use the subscription and not an Anthropic API key.

Ovid does not change a failed subscription request to API key billing.

## Terms of use

This route presents Ovid to Anthropic as Claude Code.
It uses the Claude Code OAuth client ID and the Claude Code request identity.
This use can break Anthropic's terms of use.
Anthropic can block the login or act against the account.

`CLAUDE_LOGIN_WARNING` from `ovid_core.claude` holds the warning text.
Each Claude login flow shows this text first, at every login.
Nothing records the acceptance.
A token refresh and a model request never show the warning.

## Authentication service

Import `ClaudeAuth` from `ovid_core.claude`.
It has the same shape as `CodexAuth`:

- `ClaudeAuth(store=..., http_client=..., config=...)` uses an application store.
- `ClaudeAuth.create_persistent(service='ovid-core.claude', account='default')` uses the system keyring.
- `ClaudeAuth.create_ephemeral()` keeps the tokens in process memory.

Keep the service open while Claude models can make requests.
The context manager closes only an HTTP client that the service created.

```python
async with ClaudeAuth.create_persistent() as auth:
    factory = ClaudeSubscriptionModelFactory(auth=auth)
```

Only one login can run for one `ClaudeAuth` service.
Each login keeps the stored revision from its start.
A replacement or a deletion of the tokens before the end of the login supersedes the login, so the login cannot overwrite the new state.

## Browser login

```python
login = await auth.start_browser_login()
show_login_url(login.authorization_url)
await login.wait()
```

The login starts a local callback server on `127.0.0.1`.
It uses port `54545`, and any free port when `54545` is in use.
The redirect URI is `http://localhost:<port>/callback`.

The authorization URL holds these parameters:

- `code=true`
- `client_id`
- `response_type=code`
- `redirect_uri`
- `scope`, with the scopes of the configuration
- `code_challenge` and `code_challenge_method=S256`
- `state`, a random value that is not the PKCE verifier

A callback with a wrong `state` or an `error` parameter ends the login with `ClaudeLoginRejectedError`.
When the browser cannot reach the local port, the user can paste the full redirect URL into the flow session.

## Code login

Use the code login on a remote machine or a machine without a browser.

```python
login = await auth.start_code_login()
show_login_url(login.authorization_url)
waiting = asyncio.create_task(login.wait())
await login.submit(pasted_value)
await waiting
```

The authorization URL uses the redirect URI `https://platform.claude.com/oauth/code/callback`, and no local server starts.
The Claude page then shows a `code#state` value.
`submit()` accepts these forms:

- a full redirect URL
- `code#state`
- a `code=...&state=...` query
- a bare code

A `state` that is not the login `state` ends the login with `ClaudeLoginRejectedError`.

## Code exchange

The login sends a JSON body to `token_url` with `grant_type=authorization_code`, `client_id`, `code`, `state`, `redirect_uri` and `code_verifier`.
It sends only the `Content-Type: application/json` header.

`ClaudeTokens` holds these values:

- `access_token` and `refresh_token` as `SecretStr`
- `expires_at` and the optional `refresh_expires_at`, in epoch seconds
- the optional `account_id`, `email`, `organization_id` and `organization_name`
- the granted `scopes`

When the token answer has no account or organization fields, the login reads them from `{api_base_url}/api/claude_cli/bootstrap`.
A failure of this call leaves the fields empty and does not stop the login.

## Token refresh

`ClaudeAuth` refreshes the access token when `expires_at` is less than `refresh_window_seconds` away.
The refresh sends a JSON body to `refresh_token_url` with `grant_type=refresh_token`, `client_id`, `refresh_token` and `scope`.
The `scope` value is the `refresh_scopes` of the configuration.
The request sends `Accept: application/json, text/plain, */*` and `User-Agent: axios/1.15.2`.

These rules apply to a refresh:

- Concurrent requests in one service cause one refresh.
- The service saves the new tokens with compare-and-swap. When another writer saved first, the service uses the stored tokens and does not refresh again.
- An `invalid_scope` answer causes one more refresh without `scope`.
- A cancelled request finishes a started refresh and saves its tokens before the cancellation returns. A refresh ends after 30 seconds at the latest.
- An `invalid_grant` answer ends the login, except when the description is `account_on_hold`.
  Another process can have used the refresh token first, so the service waits up to 5 seconds for a newer revision in the store and uses its tokens.
  Without a newer revision, the service deletes the refused revision, so the provider state becomes `disconnected`.
  A store without [`compare_and_delete`](codex.md#custom-storage) keeps the tokens, and the provider state becomes `rejected`.
  The service raises `ClaudeAuthError` with the text "The Claude subscription login ended. Log in again."
- Other failures keep the stored tokens.
  When the access token has not expired, the service returns it and does not try a new refresh for 10 seconds.
  When the access token has expired, or the request asks for a forced refresh, the service raises `ClaudeAuthError`.
  The code of the error is `provider_auth` when the login server refused the login with a `4xx` status other than `408` and `429`.
  The code is `provider_unavailable` when the request failed, or when the login server sent a different status or an invalid body.
- A refresh answer without account fields causes the bootstrap call of the code exchange.

A Claude login ends about 30 days after the interactive login, and a refresh does not extend this time.

## Storage

A custom store implements `ClaudeTokenStore`, with the same methods and revision rules as `CodexTokenStore`.
It can also implement [`compare_and_delete`](codex.md#custom-storage):

```python
class ClaudeTokenStore(Protocol):
    async def load(self) -> ClaudeTokens | None: ...
    async def save(self, tokens: ClaudeTokens) -> None: ...
    async def delete(self) -> None: ...
    async def load_snapshot(self) -> ClaudeTokenSnapshot: ...
    async def compare_and_swap(self, expected_revision: int, tokens: ClaudeTokens) -> bool: ...
```

`MemoryClaudeTokenStore` keeps the tokens in memory.
`KeyringClaudeTokenStore` keeps them in the system keyring under the service `ovid-core.claude`, with the lock rules of the Codex keyring store.

## OAuth configuration

Import `ClaudeOAuthConfig` from `ovid_core.claude`.

| Field | Default |
| --- | --- |
| `authorize_url` | `https://claude.ai/oauth/authorize` |
| `token_url` | `https://api.anthropic.com/v1/oauth/token` |
| `refresh_token_url` | `https://platform.claude.com/v1/oauth/token` |
| `client_id` | Claude Code OAuth client ID |
| `scopes` | `org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload` |
| `refresh_scopes` | `user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload user:plugins` |
| `callback_ports` | `(54545, 0)` |
| `callback_path` | `/callback` |
| `manual_redirect_uri` | `https://platform.claude.com/oauth/code/callback` |
| `api_base_url` | `https://api.anthropic.com` |
| `login_timeout_seconds` | `900` |
| `refresh_window_seconds` | `300` |

## Provider registration

`create_default_provider_registry` adds the provider `claude-subscription` with the label `Claude subscription` only when the application passes `claude=ClaudeProviderParts(...)`:

```python
registry = create_default_provider_registry(
    ...,
    claude=ClaudeProviderParts(auth=auth, store=token_store, model_factory=factory),
)
```

The provider comes after the Codex provider and has two flows:

- `browser`, with the label `Browser login`. Its browser interaction has `manual_input='callback_url'`.
- `code`, with the label `Paste code`. Its browser interaction has `manual_input='authorization_code'`.

Each flow session first returns a `confirmation_requested` interaction with `CLAUDE_LOGIN_WARNING`.
The session starts the login only after a `submit` with the value `accept`.
A cancel at the warning ends the session with `cancelled`, and no login starts.
A pasted value returns the final interaction of the login: `completed`, or `failed` with the reason `rejected` or `provider_error`.

`excluded_provider_ids` can remove the provider.
`create_claude_subscription_provider_definition` builds the same definition for a custom registry.
`create_claude_browser_authentication_flow` and `create_claude_code_authentication_flow` build each flow for a custom definition.

## Subscription model factory

Import `ClaudeSubscriptionModelFactory` from `ovid_core.adapters.pydantic_ai`.

```python
factory = ClaudeSubscriptionModelFactory(
    auth=auth,
    fallback=DefaultModelFactory(),
    identity=ClaudeCodeIdentity(install_id=stored_install_id),
)
handle = await factory.build(model_id='claude', config=ModelConfig(provider='claude-subscription', model='claude-sonnet-5-5'))
```

Use `provider='claude-subscription'` in `ModelConfig`.
The factory sends other providers to `fallback`, which can be any `ModelFactory`, for example a `CodexSubscriptionModelFactory`.

The factory builds a model that keeps the boundary of a server-side fallback, as [`DefaultModelFactory`](adapters.md#defaultmodelfactory) gives.

The factory builds an Anthropic model with an `httpx2` client.
Each request of this client gets these changes:

- `Authorization: Bearer <access token>` from `ClaudeAuth`, and no `x-api-key` header.
- The betas `claude-code-20250219` and `oauth-2025-04-20`, together with the betas that Pydantic AI sets. The client removes `context-1m-2025-08-07`.
- The request identity of the next section.

A `401` answer causes one forced token refresh and one more request.
A `403` answer with the text "OAuth token has been revoked" causes the same refresh and request.

A `400` answer that names beta values as unexpected for the `anthropic-beta` header causes one more request without these values.
The identity does not send these values again until the process stops.
The identity always sends `oauth-2025-04-20`.

`await factory.load_provider_options()` reads `GET {api_base_url}/v1/models` and returns one `ModelProviderOption` with the value `claude-subscription`.
The factory keeps the list for the credential revision.
A `401` or `403` answer raises `ClaudeAuthError`.
Other failures return the known `anthropic` models of Pydantic AI.

### Subscription limits

A `429` answer with the header `anthropic-ratelimit-unified-reset` becomes a `ProviderError` with these values:

- `failure_kind` is `rate_limit`.
- `provider_code` is `subscription_limit`.
- `retry_after_seconds` is the time until the reset.

The error message names the limit window and the reset time in UTC.
A provider retry does not wait longer than its maximum delay, so the run stops and does not loop.

Error answers keep only the `retry-after`, `retry-after-ms`, `request-id`, `x-request-id`, `x-ratelimit-*` and `anthropic-ratelimit-unified-*` headers.
The client removes bearer tokens, JWTs and `sk-` keys from error messages.

## Request identity

`ClaudeCodeIdentity` from `ovid_core.claude` presents each subscription request as a Claude Code request.
A model setting cannot change these parts:

- The `User-Agent: claude-cli/<version> (external, cli)`, `x-app: cli`, `anthropic-dangerous-direct-browser-access: true` and `X-Stainless-*` headers.
- The `X-Claude-Code-Session-Id` header with the Ovid conversation ID.
- A billing block and the block "You are Claude Code, Anthropic's official CLI for Claude." before the Ovid system prompt.
- The prefix `_` on each custom tool name. Ovid receives the tool names without the prefix.
- `metadata.user_id` with `device_id`, `session_id` and `account_uuid`.

`DEFAULT_CLAUDE_CODE_VERSION` sets the Claude Code version. The default is `2.1.336`.
When Anthropic rejects a request with `claude_code_version_too_old`, the identity uses the required version until the process stops.
The request then runs one more time.

An application should store one install ID and pass it as `install_id`.
Without it, the identity uses a random ID for each process, and `device_id` changes at each start.
Use one `ClaudeCodeIdentity` for each process, so that all factories share the adopted version.
