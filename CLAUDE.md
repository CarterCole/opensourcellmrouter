# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Build
cargo build

# Run (defaults to config.toml in cwd)
cargo run
cargo run -- path/to/config.toml

# Run with the `cev` classifier's model in-process (see docs/classifiers.md)
cargo run --release --features cev-local

# Tests
cargo test
cargo test router::tests   # run a single test module

# Logging level
RUST_LOG=debug cargo run
```

## Architecture

This is an async Rust proxy server (Axum + Tokio) that exposes OpenAI-compatible `/v1/chat/completions` and Anthropic-compatible `/v1/messages` (plus the OpenAI-shaped `/v1/embeddings`, `/v1/images`, `/v1/audio/speech`, `/v1/audio/transcriptions`, a Gemini Decisions passthrough at `/v1/decisions`, `/v1/systemone` for typed decisions on a discovered provider, and `/v1/models.jsonld`, the model list in the kbm vocabulary) and routes requests to one or more upstream LLM providers via a configurable pipeline.

Provider `format`s: `openai`, `anthropic`, `ollama`, `google` (Gemini native — one provider backs chat, images, embeddings and audio because Gemini models everything through `generateContent`), and `comfy` (a ComfyUI server, image generation only). The non-chat endpoints (`/v1/embeddings`, `/v1/images`, `/v1/audio/*`) bypass the router pipeline and dispatch by model name via `provider_for_model`, branching on the provider's `format` to translate to/from its native shape (see `server.rs`). `/v1/decisions` is a standalone passthrough configured by `[decisions]`, not part of the `providers`/`routers` pipeline. `/v1/systemone` needs no config: it goes to an `ollama` provider whose `/api/show` reported the `"decision"` capability for the requested model at startup discovery (`ModelRouter::decision_provider`, tracked per provider, not per model name). See `docs/providers.md`, `docs/reasoning.md`, `docs/decisions.md`.

### Pipeline

Every inbound request flows through:

```
Start → classifiers → PreRouting → routers → provider → PostResponse → response_classifiers → End → logging
```

1. Plugin `on_start` hooks
2. `classifiers` tag the request (e.g. `"vision"`, `"nsfw"`), or pick its model outright (`cev`, `llm`)
3. Plugin `pre_request` hooks (can set `forced_provider` to bypass routing)
4. `routers` chain picks a provider and optionally rewrites the model name
5. Request forwarded to the chosen provider
6. Plugin `post_response` hooks (e.g. JSON repair)
7. `response_classifiers` tag the response (e.g. `"refusal"`), written to `ChatResponse.tags`
8. Plugin `on_end` hooks
9. Request/response logged to JSONL file and/or broadcast to `/dashboard/events` SSE; `dispatch()` also returns a `DispatchOutcome` (response + request tags + provider + model) that the handlers turn into six `X-Router-*` response headers (`X-Router-Request-Tags`, `X-Router-Response-Tags`, `X-Router-Provider`, `X-Router-Model`, `X-Router-Input-Tokens`, `X-Router-Output-Tokens`) — not the body, so the OpenAI/Anthropic wire formats stay unmodified

A plugin hook returning `Flow::Stop` from `on_start`/`pre_request` skips routing and the provider call entirely (the plugin must populate `resp` itself). Errors in `on_start`/`pre_request` abort with 500; errors in `post_response`/`on_end` are logged and ignored.

### Key modules

- **`canonical.rs`** — internal `ChatRequest`/`ChatResponse` types that every wire format converts to/from. `ChatRequest.tags` and `ChatRequest.routes` are populated by classifiers; `ChatRequest.forced_provider` is set by plugins; `ChatResponse.tags` is populated by response classifiers. Neither `tags` field is mapped by the `formats/` `From` impls, so they reach clients only via the `X-Router-Request-Tags`/`X-Router-Response-Tags` headers (see `server::dispatch`).
- **`config.rs`** — TOML config deserialized at startup. Defines `RouterRule` variants, `ProviderConfig`, `PluginEntryConfig`, etc.
- **`auth.rs`** — who may call the router: `[server] api_key_env` and named `[server.api_keys]` (each key's name is the request log's `client`), and `[server.kith]` access tokens (RFC 9068 JWTs from a kith hub, checked per kith spec §3.5 against the hub's JWKS; `testdata/kith-token-vectors.json` is kith's shared vector set). `server::authorize` uses it, enforces a key's `requests_per_min`/`budget_usd`/`daily_budget_usd`/chat-only limits, and passes the caller (name + `KeyLimits`) to `dispatch` for `LogEntry.client`; `server::apply_caller` applies `x-router-provider` and a key's `providers`/`models`.
- **`spend.rs`** — each key's running spend (`[server] key_spend_file`), added in `server::broadcast` from `ModelRouter::request_cost` as requests complete, in total and per UTC day (`UtcDay`, 31 days kept); backs `budget_usd` (402 once spent) and `daily_budget_usd` (429 + `Retry-After` until 00:00 UTC).
- **`router.rs`** — `ModelRouter` walks the ordered `routers` chain. At startup it calls `discover_models()` to populate `available_models` (used by the `discover` rule for Ollama).
- **`server.rs`** — Axum routes, `AppState`, and the `dispatch()` function that orchestrates the full pipeline. Also serves the live dashboard and `POST /v1/feedback`.
- **`formats/`** — Wire-format adapters: `openai.rs`, `anthropic.rs`, `ollama.rs`, `google.rs` (Gemini native — `generateContent`/`streamGenerateContent`, plus image/embedding/speech/transcription request builders, auth via `x-goog-api-key`), `comfy.rs` (ComfyUI txt2img graph + `/history` parsing). Each chat format implements `From`/`Into` for `ChatRequest`/`ChatResponse`.
- **`plugins/mod.rs`** — `Plugin` trait and `PluginRegistry`. Plugins registered here in a fixed order; config enables/disables defaults; requests can opt in per-call via `"plugins": [{"id": "..."}]`.
- **`classifiers/mod.rs`** — `Classifier` trait/`ClassifierRegistry` (pre-routing, request tags; `keyword.rs`) and `ResponseClassifier` trait/`ResponseClassifierRegistry` (post-response, response tags; `refusal.rs`). `cev.rs` asks a [cev](https://github.com/CarterCole/rust-cev) model which configured model should answer (a pick in `ChatRequest.routes`) and takes corrections via `POST /v1/feedback`, keyed by the `x-cev-decision-id` response header. `llm.rs` asks a chat model on a configured provider (e.g. `claude-haiku-5-5`) the same question; its picks have no confidence and no decision of their own. Running both takes `mode = "teacher"` on `llm` (startup fails otherwise): each llm pick is then sent to cev, in the background, as the label for cev's decision on that request. `RouteChoice.classifier` says which made a pick; each `cev`/`llm` rule routes only on its own classifier's.
- **`health.rs`** — `HealthRegistry`: a circuit breaker per `(provider, model)` plus a provider-wide entry (`model = "*"`), fed by `server::dispatch` (`record_success`/`record_failure`, classified by `classify_failure`) and the token-free probe task in `main.rs` (`Provider::probe`). `ModelRouter::resolve_avoiding` skips ejected upstreams in every rule; failover avoids the failed pair or whole provider. Exposed at `GET /health/upstreams` and as `router.upstream.*` OTel metrics. See `docs/health.md`.
- **`speed.rs`** — times streamed replies: a `TokenClock` fed every `StreamEvent` in `server::dispatch_stream` gives time to first token (from the upstream send) and output tokens/sec after it (needs usage in the stream). Lands in `LogEntry.ttft_ms`/`tokens_per_sec`, `HealthRegistry::record_speed` (EWMA in `/health/upstreams`, `router.upstream.ttft_ms`/`tokens_per_sec` gauges) and the `router.response.*` histograms. Non-streamed requests aren't timed.
- **`upstream_status.rs`** — `UpstreamStatus`: finds `openai`/`ollama` provider origins (`base_url` minus `/v1`; providers on one server share one) that serve `GET /.well-known/llm-upstream-status` (spec `llm-upstream-status/1`, `docs/upstream-status.md`; vulcan implements it), polls them every `[server] upstream_status_secs` (one task per origin, started in `main.rs`), serves the documents verbatim at `GET /dashboard/upstreams`, and exports `router.upstream.queue.*`/`router.upstream.models.*` gauges. Read-only: routing doesn't use it.
- **`stats.rs`** — `RequestStats`: one `Sample` per finished request (time, provider, sent model, duration, TTFT, cost from `ModelRouter::request_cost`, tokens, error) for the last 7 days, recorded in `server::broadcast` and seeded from the request log at startup (`main.rs`, in the background). Backs `GET /dashboard/stats?window=1h|6h|24h|7d` (totals, a bucketed series with spend per provider and p50/p95 latency, a row per provider/model) and the dashboard's Cost & latency section. Latency percentiles leave out failed requests.
- **`ratelimit.rs`** — a `Limiter` per `Provider` (`provider.limits()`): budgets from `[providers.rate_limit]` (per minute / UTC day, requests, tokens, header-summed units like Cloudflare neurons) plus upstream `Retry-After`/`x-ratelimit-*`/`anthropic-ratelimit-*` headers, read on every chat reply. Routing skips a provider out of budget; if that's the only blocker, the client gets 429 + `Retry-After` (`ModelRouter::rate_limited_for`).
- **`kbm.rs`** — `GET /v1/models.jsonld`: the models `known_models()` lists, as JSON-LD in kb.cartercole.net's kbm vocabulary (`kbm:Model` with `modelId`, `contextWindowTokens`, `inputModality`/`outputModality`, `inFamily`, `hasCapability`). Facts come from a `[models."<id>"]` entry (`config::ModelFacts`), then the provider's discovered `ModelInfo` (Ollama's family, context window and modalities come from `/api/show` via `Provider::show_model`). See `docs/models.md`.
- **`provider.rs`** — `Provider` wraps a `ProviderConfig` and handles the actual HTTP call to the upstream, translating via `formats/`.

### Router rules (evaluated in order, first match wins)

| Rule | Matches when |
|---|---|
| `prefix` | `model` starts with `model_prefix` |
| `tag` | a classifier tag matches |
| `cev` | the `cev` classifier picked a model with at least `min_confidence` (routes to that provider + model) |
| `llm` | the `llm` classifier picked a model (routes to that provider + model) |
| `price` | picks lowest-cost candidate (pass-through if none qualify) |
| `latency` | picks lowest-latency candidate |
| `throughput` | picks highest-throughput candidate |
| `discover` | `model` is in the provider's discovered model list (Ollama only) |
| `fallback` | always resolves; scores by `quality_bias * quality - (1-quality_bias) * cost` |

A `fallback` rule is typically the last entry to ensure every request resolves.

### Adding a new plugin

1. Create `src/plugins/<name>.rs` implementing `Plugin` for a unit struct
2. Register it in `PluginRegistry::from_config` in `src/plugins/mod.rs`
3. Document its `id()` and any config settings it reads via `ctx.settings`
4. List any settings a request's `plugins` entry may override in `request_settings()` (default: none — e.g. `pareto-router` allows `tier` but not `tiers`)

### Adding a new classifier

1. Create `src/classifiers/<name>.rs` implementing `Classifier`
2. Register it in `ClassifierRegistry::from_config` in `src/classifiers/mod.rs`

### Adding a new response classifier

1. Create `src/classifiers/<name>.rs` implementing `ResponseClassifier`
2. Register it in `ResponseClassifierRegistry::from_config` in `src/classifiers/mod.rs`
3. Enable it via `[response_classifiers.<id>]` in config; tags it produces land in `ChatResponse.tags` and the `X-Router-Tags` response header

### Dashboard

`GET /dashboard` serves an embedded HTML page (`static/dashboard.html`) that streams live request events via SSE from `/dashboard/events`, and draws spend and latency over time from `/dashboard/stats` (see `stats.rs`). Disable with `dashboard = false` under `[server]` in config.

### Logging

When `[logging] enabled = true`, every request/response is appended as a JSONL line to `path`. The same JSON is also broadcast to the SSE feed, so the dashboard and file log are always in sync.
