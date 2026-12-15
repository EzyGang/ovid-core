# Observe agents

Ovid Core gives three observability signals:

- OpenTelemetry spans from Pydantic AI instrumentation.
- Classified failure events in agent streams.
- Standard Python log records for each run.

Core does not install an exporter, a tracer provider, or a log handler.
The application owns this setup.

## Traces

Pydantic AI creates the spans.
Core maps `ObservabilityConfig` to the Pydantic AI instrumentation settings of each agent.

### Automatic instrumentation

The default value of `ObservabilityConfig.enabled` is `'auto'`.
With `'auto'`, the compiler instruments the agent only when the application installed an OpenTelemetry tracer provider.
The proxy and no-op tracer providers of the OpenTelemetry API do not count as installed.
When no tracer provider is installed, the agent has no instrumentation and creates no spans.

The compiler makes this decision when it builds the agent.
Install the tracer provider before you call `AgentFactory.build`.
An agent that the factory built earlier stays without instrumentation.

Set `enabled=True` to instrument the agent at all times.
Set `enabled=False` to turn off instrumentation for the agent.

With `'auto'`, an agent records spans when the application installed OpenTelemetry for another reason.
Set `enabled=False` on agents that must not record spans.

### Set up OpenTelemetry

Install the OpenTelemetry SDK and an exporter in the application.
Then install the tracer provider before you build the agents:

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider = TracerProvider(resource=Resource.create({'service.name': 'release-advisor'}))
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)

agent = await factory.build(definition)
```

### Set up Logfire

Logfire installs a global tracer provider when you call `logfire.configure()`.
Call it before you build the agents:

```python
import logfire

logfire.configure(service_name='release-advisor')

agent = await factory.build(definition)
```

### Span attributes

The agent run span has these attributes from Ovid Core:

- `ovid.core.version`: the installed version of `ovid-core`.
- Each key and value of `ObservabilityConfig.attributes`.

Core does not know the ID that a server registration gives to an agent.
Put the agent ID in `attributes` when your telemetry must show it:

```python
definition = AgentDefinition(
    model=ModelRef(name='answer'),
    deps_type=AppDeps,
    output_type=Answer,
    observability=ObservabilityConfig(attributes={'ovid.agent.id': 'release-advisor'}),
)
```

Service attributes, for example `service.name`, belong in the OpenTelemetry resource of the tracer provider.

### Content

By default, spans do not contain prompts, completions, tool arguments, tool results, binary content, or model request parameters.
Set `include_content=True` to record this content.

Content can contain personal data and secrets.
Set `include_content=True` only when the telemetry destination is safe for this data.

## Failure events

Each `RunFailedEvent` has a classification of the failure:

| Field | Meaning |
| --- | --- |
| `code` | An `ErrorCode` value. |
| `retryable` | `true` when the same request can succeed later without a change. |
| `details` | Safe structured data about the failure. |

A provider failure puts the fields of the provider error in `details`:

```json
{
  "kind": "run_failed",
  "error_type": "ProviderError",
  "message": "Provider request failed (rate_limit, status 429). The provider asked for a wait of 2 seconds before a retry",
  "code": "provider_rate_limit",
  "retryable": true,
  "details": {
    "failure_kind": "rate_limit",
    "status_code": 429,
    "provider_code": "rate_limit_exceeded",
    "retry_after_seconds": 2.0
  }
}
```

The event removes each `details` key that identifies a secret value.
The key filter is the same filter that `ResultMetadataEntry` uses.
[Error codes](../api/errors.md#error-codes) gives all codes.

## Logs

The adapter writes run records to the standard `logging.getLogger('ovid_core')` logger:

| Level | Message |
| --- | --- |
| `INFO` | `Agent run started: run_id=<id> conversation_id=<id>` |
| `INFO` | `Agent run ended: run_id=<id> conversation_id=<id>` |
| `INFO` | `Agent run cancelled: run_id=<id> conversation_id=<id>` |
| `WARNING` | `Agent run failed: run_id=<id> conversation_id=<id> error_type=<name>` |

The records never contain prompts, model output, tool data, or error messages.
Configure a handler to see them:

```python
import logging

logging.basicConfig(level=logging.INFO)
```
