# Telemetry (OpenTelemetry)

When enabled, every request produces an OTel trace, contributes to a handful
of request-count/latency/token metrics, and has its `tracing::*!` log calls
exported as OTel log records — all via OTLP/HTTP to a collector or backend
of your choice. Disabled by default; omitting `[telemetry]` from
`config.toml` leaves the router's behavior unchanged from before this
feature existed.

## What gets traced

```text
request (tower_http root span, one per HTTP request)
  └─ dispatch (or dispatch_stream) — fields: request_id, provider, model, tags
       └─ provider.send — fields: provider, model
            └─ provider.http — fields: provider, kind (openai_chat, ollama_chat, ...)
```

For streaming requests (`stream: true`), a second span, `dispatch_stream.body`,
covers the lifetime of the spawned task that proxies the SSE stream to the
client — `dispatch_stream` itself only covers setup (classify, route, open
the upstream connection), since the proxy loop outlives the handler's return.
Both spans share the same trace id.

## What gets measured

Recorded once per upstream attempt (a failed attempt the router then fails
over counts as one `error = true` request), tagged with `provider`, `model`
(sent upstream), `requested_model` (what the client asked for) and `error`:

| Instrument | Type | Meaning |
|---|---|---|
| `router.requests` | counter | Upstream attempts |
| `router.request.duration_ms` | histogram | End-to-end pipeline duration; buckets 50 ms – 300 s |
| `router.tokens.input` | counter | Input tokens (omitted on error) |
| `router.tokens.output` | counter | Output tokens (omitted on error) |

And once per streamed reply, for its speed (see
[health.md](health.md#speed)), by `provider`, `model` and `requested_model`:

| Instrument | Type | Meaning |
|---|---|---|
| `router.response.ttft_ms` | histogram | Time from sending the request upstream to the first token; buckets 50 ms – 120 s |
| `router.response.tokens_per_sec` | histogram | Output tokens per second after the first token; buckets 1 – 1000 |

And once per finished request, for how it was classified:

| Instrument | Attributes | Meaning |
|---|---|---|
| `router.request.tags` | `tag` | Classifier tags (`none` when untagged) |
| `router.response.tags` | `tag` | Response-classifier tags, e.g. `refusal` |
| `router.classifier.picks` | `classifier`, `provider`, `model` | `cev`/`llm` picks, whether or not a rule acted on them |
| `router.plugins` | `plugin` | Plugins that changed the request or response |

And for upstream health ([health.md](health.md)):

| Instrument | Type | Attributes |
|---|---|---|
| `router.upstream.healthy` | gauge: 1 healthy, 0.5 half-open, 0 ejected | `provider`, `model` (`*` = whole provider) |
| `router.upstream.latency_ms` | gauge: average latency of successful requests | `provider`, `model` |
| `router.upstream.ttft_ms` | gauge: average time to first token of streamed replies | `provider`, `model` |
| `router.upstream.tokens_per_sec` | gauge: average tokens per second of streamed replies | `provider`, `model` |
| `router.upstream.ejections` | counter | `provider`, `model`, `reason` |
| `router.upstream.probes` | counter | `provider`, `result` (`ok`/`fail`) |
| `router.ratelimit.used` / `router.ratelimit.limit` | gauge | `provider`, `scope`, `window` |
| `router.ratelimit.remaining` | gauge: as the upstream reported | `provider`, `scope`, `kind` |
| `router.ratelimit.blocked` | gauge: 1 while held off | `provider`, `scope` |

And from upstreams that report their own queue and models
([upstream-status.md](upstream-status.md)), all gauges:

| Instrument | Attributes | Meaning |
|---|---|---|
| `router.upstream.status.supported` | `origin` | 1 while the origin serves `llm-upstream-status`, else 0 |
| `router.upstream.queue.running` / `.waiting` | `origin`, `server` | Requests the upstream is running / has queued |
| `router.upstream.queue.oldest_wait_ms` | `origin`, `server` | How long the oldest queued request has waited (0: none) |
| `router.upstream.models.scheduled_loads` | `origin`, `server` | Model loads the upstream's queue will cause |
| `router.upstream.models.resident` | `origin`, `server`, `model` | 1 per model the upstream has loaded |
| `router.upstream.models.loading` | `origin`, `server`, `model` | 1 while the upstream loads this model |

## What gets logged

The existing `tracing::info!`/`warn!` call sites throughout the router (e.g.
model discovery in `router.rs`, startup in `main.rs`) are bridged into OTel
log records via `opentelemetry-appender-tracing`, exported alongside traces
and metrics — no new log call sites, no change to the existing JSONL request
log (`[logging]`) or dashboard SSE feed, which remain the primary
structured-data surfaces for request auditing.

## Config

```toml
[telemetry]
enabled       = true
otlp_endpoint = "http://localhost:4318"   # OTLP/HTTP endpoint
service_name  = "opensourcellmrouter"
sample_ratio  = 1.0                       # trace sampling, 0.0-1.0
```

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turn OTel export on. When `false` (or the section is omitted), no exporters are constructed and `tracing` behaves exactly as without this feature. |
| `otlp_endpoint` | `http://localhost:4318` | OTLP/HTTP base endpoint; `/v1/traces`, `/v1/metrics` and `/v1/logs` are appended. |
| `service_name` | `opensourcellmrouter` | `service.name` resource attribute. |
| `sample_ratio` | `1.0` | Fraction of traces sampled. Applies to traces only — metrics and logs are always exported in full when enabled. |

A collector that wants auth gets it from the standard env var, e.g. in `.env`:
`OTEL_EXPORTER_OTLP_HEADERS=Authorization=Bearer%20<token>` (values are URL-encoded).

## Correlating a log line with its trace

Every `Complete` event in the JSONL request log (`[logging]`) and SSE feed
now carries a `trace_id` field (a hex string, `null` when telemetry is
disabled). Paste it into your backend's trace search (e.g. Jaeger's
"Trace ID" search box) to jump straight from a logged request to its trace.

The request log holds every prompt and reply. Before shipping it to a log
store, set `[logging] bodies = false`: lines keep who, which model, timing,
tags, usage, errors and `trace_id`, with `system`, `messages` and the reply's
text and tool calls emptied. The dashboard feed still shows them.

## Local verification

```bash
docker run -d --name jaeger \
  -p 16686:16686 -p 4317:4317 -p 4318:4318 \
  jaegertracing/all-in-one:latest
```

Jaeger's all-in-one image accepts OTLP directly on 4317/4318 — no separate
collector needed for local testing. Set `[telemetry] enabled = true`,
`otlp_endpoint = "http://localhost:4318"`, run the router, send a few
requests, then open `http://localhost:16686` and search for service
`opensourcellmrouter`.

Note that both the trace batch processor and the metrics periodic reader
buffer in memory and flush on an interval (or on graceful shutdown) — sending
one request and immediately killing the process may not be enough time to
see it exported.
