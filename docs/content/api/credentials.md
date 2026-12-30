# Credentials

Configuration stores serializable references, never resolved secrets.
Resolver implementations return Pydantic `SecretStr` values.

## Credential references

Import credential reference types from `ovid_core.credentials.models`.
`CredentialRef` is a Pydantic discriminated union on `kind`.

| Model | Fields | Serialized example |
| --- | --- | --- |
| `EnvironmentCredentialRef` | `kind='environment'`, non-empty `variable` | `{'kind': 'environment', 'variable': 'OPENAI_API_KEY'}` |
| `NamedCredentialRef` | `kind='named'`, non-empty `name` | `{'kind': 'named', 'name': 'production-openai'}` |
| `FileCredentialRef` | `kind='file'`, `path: Path` | `{'kind': 'file', 'path': '~/.secrets/token'}` |
| `CallbackCredentialRef` | `kind='callback'`, non-empty `callback` | `{'kind': 'callback', 'callback': 'application-resolver'}` |
| `StoreCredentialRef` | `kind='store'`, non-empty `store` and `name` | `{'kind': 'store', 'store': 'vault', 'name': 'openai'}` |

`FileCredentialRef` expands `~` during validation.
The reference does not read the file.

The application defines behavior for these references:

- named references
- callback references
- file references
- external-store references

```python
from ovid_core.credentials.models import CredentialRef
from pydantic import TypeAdapter

reference = TypeAdapter(CredentialRef).validate_python(
    {'kind': 'environment', 'variable': 'OPENAI_API_KEY'}
)
```

## Resolver protocol

Import from `ovid_core.credentials.resolvers`.

```python
class CredentialResolver(Protocol):
    async def resolve(self, reference: CredentialRef) -> SecretStr: ...
```

A resolver raises `CredentialError` when it cannot resolve a supported reference.

Do not put secret values in these locations:

- exceptions
- configuration
- logs
- serialized DTOs

## Provider API-key callback

`ProviderAPIKeyResolver` is an async callable:

```python
async def provider_api_key(model_id: str, provider: str) -> SecretStr | None: ...
```

Pass this callable to `AgentFactory(provider_api_key=...)`.

The default model factory calls `provider_api_key` during construction.
Compiled agents use Pydantic AI `SelectModel` to resolve credentials before each new logical model request.
This applies to normal and streamed agent runs.

Return a `SecretStr` to inject the current key into the provider.

Changed keys apply to subsequent requests without restarting the agent turn.
Active requests and streams keep their original provider until they finish.
The factory reuses the model when the resolved key is unchanged.
Configured settings and concurrency limits remain effective after rotation.
Resolver failures stop the request instead of reusing a stale key.

Pydantic AI owns the selected models and their lifetimes.
Same-step continuations keep their selected model.
Direct calls to `handle.runtime` use the initial model snapshot and do not resolve credentials again.

Return `None` to use the provider environment or native authentication.

This callback supports application-owned storage.
It does not put the key in `OvidConfig` or modify process environment variables.


## Provider authentication registry

Import provider authentication contracts from `ovid_core.authentication`.

`ProviderRegistry` supplies:

- enabled providers
- authentication flows
- connection state
- authenticated model options

`get_status()` returns one of these states for each provider:

- `connected`: a login or an API key is saved.
- `rejected`: a login is saved, and the provider refused it.
- `disconnected`: no login or API key is saved.
- `pending` and `failed`: a sign-in is open, or the last sign-in failed. These states come from the `active` argument, for example from `SignInSessions.states`.

An entry of `active` replaces the state of its provider.
`configured` is `True` when at least one provider is `connected` or `rejected`.

A subscription login is refused in these cases:

- The login server answers a token refresh with a `4xx` status other than `408` and `429`.
- The provider still refuses the access token after a forced token refresh.

A new login, a successful token refresh, and a logout remove the `rejected` state.
A new process does not know an earlier refusal.

`get_model_options()` loads the models of all connected providers:

- The result leaves out each provider that raises `CredentialError`, and `rejected` contains the IDs of these providers in definition order.
- If every connected provider raises `CredentialError`, the method raises `ProviderLoginError`. The message names the providers, for example `Codex subscription rejected the saved login`.
- If a provider raises `CredentialError` or `ModelResolutionError` with the code `provider_unavailable`, the method raises `ProviderLoginError`, also when other providers work. The message is, for example, `Codex subscription cannot be reached. Check the network connection and try again.`
- The result leaves out each provider that raises `ProviderPackageError`, because its installed package does not load. If no other provider is connected, the method raises that error.
- If a provider raises a different exception, such as `ModelResolutionError` for an invalid model catalog, the method raises that exception.
- If no provider is connected, the method raises `AuthenticationError`.

The default registry reads the models of an API key provider again at each call.
The result thus contains the models of a price update that ended after the start of the application.

`fetch_models()` raises `ModelResolutionError` when the model-option loader returns the options of a different provider.

Each `ProviderDefinition` supplies:

- a stable provider ID and label
- one or more `AuthenticationFlow` implementations
- a `ProviderCredentialBinding`
- an async model-option loader
- an optional async `is_login_rejected` callable that tells whether the provider refused the saved login

`AuthenticationFlowSession` returns transport-neutral interactions for:

- URL display
- secret input
- progress
- completion
- failure

Interactions contain only:

- semantic input kinds
- progress stages
- failure reasons

They do not contain:

- UI messages
- prompts
- placeholders
- instructions
- completion text

Applications render these interactions and provide concrete credential stores.

`create_default_provider_registry` automatically includes:

- every Pydantic AI model provider whose installed adapter accepts an API key
- Codex browser and device authentication
- Claude browser and code authentication, when the application passes `claude=ClaudeProviderParts(...)`
- caller-supplied custom definitions

Ovid Core installs all Pydantic AI model-provider extras, so the default registry exposes the complete upstream provider catalog.

Pass `excluded_provider_ids` to remove providers.

Pass `custom_definitions` to add providers or replace a generated definition with the same ID.

Provider modules own provider-specific behavior.

The registry and application surfaces contain no provider-specific dispatch.

`create_default_provider_registry` and `create_codex_subscription_provider_definition` require `http_client: httpx2.AsyncClient`.
The Codex browser flow uses this client to submit the callback URL.
The Claude browser flow uses the same client.

A browser interaction sets `manual_input` when the user can paste a value instead of using the browser redirect:

- `callback_url`: the user pastes the full redirect URL.
- `authorization_code`: the user pastes the code that the provider page shows.
- `None`: the flow accepts no pasted value.

A `confirmation_requested` interaction holds a `message` that the application shows to the user.
The session continues after a `submit` with the value `accept`.
The input kind of this answer is `confirmation`.

### Sign-in sessions

`AuthenticationService(registry)` signs a user in to the providers of a registry:

| Method | Effect |
| --- | --- |
| `start(provider_id, flow_id)` | Cancel the open session of the provider, start a new one, and return its `session_id` and its first interaction |
| `poll(session_id)` | Return the next interaction, or `None` |
| `submit(session_id, value)` | Send the input of the user, and return the next interaction |
| `cancel(session_id)` | Cancel the session, and return the new status |
| `disconnect(provider_id)` | Cancel the open session of the provider, delete its credentials, and return the new status |
| `get_status()`, `is_connected(provider_id)`, `get_model_options()` | The answers of the registry. The status contains `pending` and `failed`. |

`SignInSessions` is the part without a registry. Use it when the owner of a session is not a provider.
It keeps one session for each owner, and its `states` attribute is an `active` argument for `ProviderRegistry.get_status`.
Operations on one owner run one after the other, also when several clients call them at the same time.
Thus a sign-out also ends a session whose start did not end yet.
An ended, cancelled or replaced session raises `AuthenticationError` for each later call.

[`build_authentication_commands`](server.md#command-sets) gives a stdio client these operations.

### Store sign-in tokens

A store of OAuth tokens implements `TokenStore`, which [Codex authentication](codex.md) describes.
`model_dump_json` hides each `SecretStr`, so use `TokenCodec` to convert the tokens to text and back:

```python
from ovid_core.claude import ClaudeTokens
from ovid_core.errors import ClaudeAuthError
from ovid_core.oauth import TokenCodec

codec = TokenCodec(ClaudeTokens, error=ClaudeAuthError)
text = codec.encode(tokens)
restored = codec.decode(text)
```

- The text contains the secrets. Encrypt it, or write it only to a protected store.
- `decode` raises `error` for a text that is not valid. The error does not contain the text. The default is `CredentialError`.
- The codec works for each Pydantic model, for example `CodexTokens`, `ClaudeTokens` and `MCPOAuthRecord`.

## Environment resolver

```python
class EnvironmentCredentialResolver:
    def __init__(self, environment: Mapping[str, str] | None = None) -> None: ...
    async def resolve(self, reference: CredentialRef) -> SecretStr: ...
```

With no mapping, the constructor copies `os.environ`.
A supplied mapping gives deterministic behavior in tests and applications.

`resolve` accepts only `EnvironmentCredentialRef`.
It raises `CredentialError` for unsupported kinds or missing variables.

```python
from ovid_core.credentials.models import EnvironmentCredentialRef
from ovid_core.credentials.resolvers import EnvironmentCredentialResolver

resolver = EnvironmentCredentialResolver({'TOKEN': 'secret'})
secret = await resolver.resolve(EnvironmentCredentialRef(variable='TOKEN'))
```

## Secret environment variables

Import these values from `ovid_core.credentials`:

| Name | Content |
| --- | --- |
| `PROVIDER_SECRET_VARIABLES` | The names of the secret variables of each model provider |
| `SECRET_VARIABLES` | All these names. Use their values in a [`SecretRedactor`](agents.md#secret-redaction). |
| `MODEL_KEY_VARIABLES` | The names that only a model provider needs. Remove them from the environment of the commands that an agent runs. |

`MODEL_KEY_VARIABLES` does not contain variables that common command line tools need.
These are `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `CLOUDFLARE_API_TOKEN`, `GITHUB_TOKEN`, `SNOWFLAKE_TOKEN`, and `VERCEL_OIDC_TOKEN`.
