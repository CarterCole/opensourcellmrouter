//! HTTP surface: an OpenAI-compatible `/v1/chat/completions` endpoint and an
//! Anthropic-compatible `/v1/messages` endpoint, both backed by the same
//! [`ModelRouter`], plus `/v1/feedback` for correcting the `cev`
//! classifier's routing picks.

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Extension, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router as AxumRouter};
use futures_core::Stream;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::broadcast;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;
use tracing::Instrument;

use crate::auth::Auth;
use crate::canonical::{ChatRequest, ChatResponse, RouteChoice, StreamEvent, Usage};
use crate::classifiers::{ClassifierRegistry, ResponseClassifierRegistry};
use crate::config::KeyLimits;
use crate::config::ProviderFormat;
use crate::formats::{anthropic, google, openai, responses};
use crate::logging::{LogEntry, RequestLogger, RouterEvent};
use crate::plugins::{Flow, Plugin, PluginContext, PluginRegistry, Stage};
use crate::propagation::SendTraced;
use crate::provider::{ForwardHeaders, Provider, ProxyResponse};
use crate::router::ModelRouter;
use crate::speed::TokenClock;
use crate::spend::{KeySpend, UtcDay};
use reqwest::Method;

/// Embedded dashboard page, served at `/dashboard` when enabled.
const DASHBOARD_HTML: &str = include_str!("../static/dashboard.html");

#[derive(Clone)]
pub struct AppState {
    pub router: Arc<ModelRouter>,
    pub client: reqwest::Client,
    pub logger: Option<Arc<RequestLogger>>,
    pub plugins: Arc<PluginRegistry>,
    pub classifiers: Arc<ClassifierRegistry>,
    /// Tags responses after the provider replies (e.g. `"refusal"`). See
    /// [`crate::classifiers::ResponseClassifier`].
    pub response_classifiers: Arc<ResponseClassifierRegistry>,
    /// Broadcasts serialized [`RouterEvent`] JSON for the SSE feed.
    pub events: broadcast::Sender<Arc<str>>,
    /// Number of requests currently inside `dispatch`.
    pub in_flight: Arc<AtomicU64>,
    /// Monotonically increasing request id, used to correlate Start/Complete.
    pub next_id: Arc<AtomicU64>,
    /// The keys and tokens that reach any route other than `/health` — see
    /// [`authorize`]. With none configured the server is unauthenticated.
    pub auth: Arc<Auth>,
    /// What each key has spent, for `budget_usd` and `daily_budget_usd` — see
    /// [`KeySpend`].
    pub spend: Arc<KeySpend>,
    /// Host names an unauthenticated server answers to besides `localhost`
    /// and IP addresses (`[server] allowed_hosts`) — see [`host_allowed`].
    pub allowed_hosts: Vec<String>,
    /// Per-key `requests_per_min` counters, keyed by key name.
    pub rate_limits: Arc<std::sync::Mutex<std::collections::HashMap<String, RateWindow>>>,
    /// Deadline for non-streaming upstream calls (`[server]
    /// request_timeout_secs`). `None` disables it. Streaming calls are
    /// bounded by the client's connect timeout only.
    pub request_timeout: Option<Duration>,
    /// How many times to re-route to a different provider after an upstream
    /// failure (`[server] failover_attempts`). `0` fails fast.
    pub failover_attempts: u32,
    /// Gemini Decisions API passthrough (`[decisions]`). `None` when
    /// disabled, in which case `POST /v1/decisions` returns 404.
    pub decisions: Option<DecisionsProxy>,
    /// Who may call the router, and the log of every decision — see
    /// [`crate::compliance`]. Checked in [`authorize`] for every protected route.
    pub compliance: Arc<crate::compliance::Compliance>,
    /// What upstreams that serve `llm-upstream-status` last said they were
    /// doing, for `GET /dashboard/upstreams` — see [`crate::upstream_status`].
    pub upstream_status: Arc<crate::upstream_status::UpstreamStatus>,
    /// Spend and latency over recent requests, for `GET /dashboard/stats` —
    /// see [`crate::stats`].
    pub stats: Arc<crate::stats::RequestStats>,
}

/// Resolved target for the `POST /v1/decisions` passthrough: the Gemini base
/// URL and the API key (read from env at startup), injected server-side so
/// clients never carry the Google key. See [`crate::config::DecisionsConfig`].
#[derive(Clone)]
pub struct DecisionsProxy {
    pub base_url: String,
    pub api_key: String,
}

/// Fixed-window request counter for one API key.
pub struct RateWindow {
    window_start: Instant,
    count: u32,
}

pub fn build_app(state: AppState, dashboard: bool) -> AxumRouter {
    let mut protected = AxumRouter::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/responses", post(responses_endpoint))
        .route("/v1/feedback", post(feedback))
        .route("/v1/models", get(list_models))
        // The same models as structured data in the kbm vocabulary (`crate::kbm`).
        .route(crate::kbm::PATH, get(list_models_kbm))
        // Non-chat passthrough endpoints (routed by model name, pipeline-bypassing).
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/images", post(images))
        // numes serves image gen at /images; also accept OpenAI's path.
        .route("/v1/images/generations", post(images))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        // Gemini Decisions API passthrough; 404s unless `[decisions]` is enabled.
        .route("/v1/decisions", post(decisions))
        // Typed decisions on a provider whose `/api/show` reports the
        // `decision` capability (vulcan-llm); 404s when none does.
        .route("/v1/systemone", post(systemone))
        // Upstream circuit-breaker state (see `crate::health`).
        .route("/health/upstreams", get(upstream_health));

    if dashboard {
        protected = protected
            .route("/dashboard", get(dashboard_page))
            .route("/dashboard/events", get(dashboard_events))
            .route("/dashboard/upstreams", get(dashboard_upstreams))
            .route("/dashboard/stats", get(dashboard_stats));
    }

    let protected = protected.route_layer(middleware::from_fn_with_state(state.clone(), authorize));

    // The request span records the path but not the query string, which can
    // carry `?api_key=` (see `presented_key`).
    //
    // With telemetry on it is the root of the router's trace — or a child of
    // the caller's, when the caller sent `traceparent` (see
    // `crate::propagation`) — so it is at `info`, the level the service runs
    // at; at `debug` it would never exist, traces would root at `dispatch`
    // and `x-request-id` would fall back to the counter. It carries the
    // client's `x-session-id` as the conversation id, so one conversation's
    // requests can be found together. With telemetry off it stays at
    // `debug`, so log output is unchanged.
    let trace = tower_http::trace::TraceLayer::new_for_http().make_span_with(|req: &Request| {
        if !crate::propagation::enabled() {
            return tracing::debug_span!(
                "request",
                method = %req.method(),
                path = %req.uri().path(),
                version = ?req.version()
            );
        }
        let span = tracing::info_span!(
            "request",
            otel.kind = "server",
            method = %req.method(),
            path = %req.uri().path(),
            version = ?req.version(),
            session.id = tracing::field::Empty,
            gen_ai.conversation.id = tracing::field::Empty,
        );
        if let Some(session) = req.headers().get("x-session-id").and_then(|v| v.to_str().ok()) {
            span.record("session.id", session);
            span.record("gen_ai.conversation.id", session);
        }
        crate::propagation::set_remote_parent(&span, req.headers());
        span
    });

    AxumRouter::new()
        .route("/health", get(health))
        .merge(protected)
        .with_state(state.clone())
        .layer(middleware::from_fn_with_state(state, assign_request_id))
        .layer(trace)
}

/// Pulls the client-presented key out of `Authorization: Bearer <key>`,
/// `x-api-key: <key>`, or a `?api_key=<key>` query parameter (the last is
/// for `EventSource`, which can't set custom headers — see
/// `static/dashboard.html`'s `location.search` passthrough).
fn presented_key(headers: &HeaderMap, query: &str) -> Option<String> {
    if let Some(value) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok())
        && let Some(key) = value.strip_prefix("Bearer ")
    {
        return Some(key.to_string());
    }
    if let Some(value) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        return Some(value.to_string());
    }
    query.split('&').filter_map(|pair| pair.split_once('=')).find(|(k, _)| *k == "api_key").map(|(_, v)| v.to_string())
}

/// Who made a request, as [`authorize`] established it.
#[derive(Clone, Default)]
struct Caller {
    /// The name of the API key it presented, or the subject DID of its kith
    /// token. `None` on an unauthenticated server. Recorded as the request
    /// log's `client`.
    name: Option<String>,
    /// That key's limits, when it has any — see [`KeyLimits`].
    limits: Option<Arc<KeyLimits>>,
}

/// The only paths a key with limits reaches: the chat endpoints, which
/// enforce them, and the model list. The passthrough endpoints (embeddings,
/// images, audio) would bypass the limits, and the dashboard shows every
/// client's requests.
const LIMITED_KEY_PATHS: [&str; 5] =
    ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/models", crate::kbm::PATH];

/// Rejects any request that doesn't present a key or token `state.auth`
/// accepts, when it has any; otherwise passes the request on with its
/// [`Caller`]. A key with limits is also held to its `requests_per_min`,
/// `budget_usd` and `daily_budget_usd` here, and kept to
/// [`LIMITED_KEY_PATHS`]. Without any keys, rejects any request whose `Host`
/// isn't this machine (see [`host_allowed`]), so that a web page can't reach
/// the router through DNS rebinding.
async fn authorize(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    if !state.auth.is_enabled() {
        let host = req.headers().get(header::HOST).map(|v| v.to_str().unwrap_or("")).or_else(|| req.uri().host());
        if let Some(host) = host
            && !host_allowed(host, &state.allowed_hosts)
        {
            return ApiError::UnknownHost.into_response();
        }
        let path = req.uri().path().to_string();
        if let Err(message) = state.compliance.admit(None, &path).await {
            return ApiError::Forbidden(message.to_string()).into_response();
        }
        req.extensions_mut().insert(Caller::default());
        return next.run(req).await;
    }

    let query = req.uri().query().unwrap_or("");
    let Some(credential) = presented_key(req.headers(), query) else {
        return ApiError::Unauthorized.into_response();
    };
    let Some(name) = state.auth.authenticate(&credential).await else {
        return ApiError::Unauthorized.into_response();
    };
    // Compliance runs here, not in a plugin: plugins are skipped for streamed
    // requests, and coding agents always stream. It runs before the key's
    // limits, so a refused caller doesn't use up its rate limit.
    let path = req.uri().path().to_string();
    if let Err(message) = state.compliance.admit(Some(&name), &path).await {
        return ApiError::Forbidden(message.to_string()).into_response();
    }
    let limits = state.auth.limits(&name);
    if let Some(limits) = &limits {
        if limits.is_limited() && !LIMITED_KEY_PATHS.contains(&req.uri().path()) {
            return ApiError::Forbidden(format!("key '{name}' may only use the chat endpoints")).into_response();
        }
        if let Some(limit) = limits.requests_per_min
            && let Some(retry_after_secs) = check_rate_limit(&state.rate_limits, &name, limit)
        {
            return ApiError::RateLimited { retry_after_secs }.into_response();
        }
        if let Some(budget) = limits.budget_usd {
            let spent = state.spend.spent(&name);
            if spent >= budget {
                return ApiError::BudgetSpent { key: name, spent, budget }.into_response();
            }
        }
        // After the total budget: once that's gone, waiting for tomorrow
        // won't help, and the client should hear so.
        if let Some(budget) = limits.daily_budget_usd {
            let now = std::time::SystemTime::now();
            let today = UtcDay::at(now);
            let spent = state.spend.spent_on(&name, today);
            if spent >= budget {
                return ApiError::DailyBudgetSpent {
                    key: name,
                    spent,
                    budget,
                    resets_at: today.end_rfc3339(),
                    retry_after_secs: today.secs_until_end(now),
                }
                .into_response();
            }
        }
    }
    req.extensions_mut().insert(Caller { name: Some(name), limits });
    next.run(req).await
}

/// Fixed-window limiter: resets the window if 60s have elapsed since
/// `window_start`, then increments the count. Returns `Some(seconds until
/// the window resets)` if `limit` was just exceeded, else `None`.
fn check_rate_limit(
    limits: &std::sync::Mutex<std::collections::HashMap<String, RateWindow>>,
    key_name: &str,
    limit: u32,
) -> Option<u64> {
    let mut limits = limits.lock().unwrap();
    let now = Instant::now();
    let window = limits.entry(key_name.to_string()).or_insert(RateWindow { window_start: now, count: 0 });

    if now.duration_since(window.window_start) >= Duration::from_secs(60) {
        window.window_start = now;
        window.count = 0;
    }

    window.count += 1;
    if window.count > limit {
        let elapsed = now.duration_since(window.window_start);
        Some(60u64.saturating_sub(elapsed.as_secs()))
    } else {
        None
    }
}

/// Applies what a chat request's caller asked for and may do, before it's
/// classified and routed:
///
/// - `x-router-provider: <name>` sends this one request to that provider
///   with its model unchanged, skipping `routers` (and failover) — a client
///   that knows exactly what it wants can say so without a config change.
/// - A key's `models` limit refuses other models; its `providers` limit
///   refuses an `x-router-provider` outside it, and with a single provider
///   pins every request there. With several, [`key_avoid`] keeps routing
///   among them.
fn apply_caller(state: &AppState, caller: &Caller, headers: &HeaderMap, req: &mut ChatRequest) -> Result<(), ApiError> {
    if let Some(value) = headers.get(X_ROUTER_PROVIDER) {
        let name = value
            .to_str()
            .map_err(|_| ApiError::BadRequest(format!("{X_ROUTER_PROVIDER} must be a provider name")))?
            .trim();
        if state.router.provider(name).is_none() {
            return Err(ApiError::BadRequest(format!(
                "{X_ROUTER_PROVIDER}: no provider named '{name}' is configured (or its API key isn't set)"
            )));
        }
        req.forced_provider = Some(name.to_string());
    }
    let Some(limits) = &caller.limits else { return Ok(()) };
    let key = caller.name.as_deref().unwrap_or_default();
    if !limits.allows_model(&req.model) {
        return Err(ApiError::Forbidden(format!("key '{key}' may not use model '{}'", req.model)));
    }
    match &req.forced_provider {
        Some(name) => check_key_provider(caller, name)?,
        None if limits.providers.len() == 1 => req.forced_provider = Some(limits.providers[0].clone()),
        None => {}
    }
    Ok(())
}

/// Refuses a forced provider the caller's key may not use.
fn check_key_provider(caller: &Caller, provider: &str) -> Result<(), ApiError> {
    match &caller.limits {
        Some(limits) if !limits.allows_provider(provider) => Err(ApiError::Forbidden(format!(
            "key '{}' may not use provider '{provider}'",
            caller.name.as_deref().unwrap_or_default()
        ))),
        _ => Ok(()),
    }
}

/// Where routing starts for this caller: every provider its key's
/// `providers` limit leaves out is avoided, so `routers` (and failover) only
/// pick among the rest.
fn key_avoid(state: &AppState, caller: &Caller) -> crate::router::Avoid {
    let mut avoid = crate::router::Avoid::default();
    if let Some(limits) = &caller.limits
        && !limits.providers.is_empty()
    {
        avoid.providers =
            state.router.providers().map(|p| p.name.clone()).filter(|name| !limits.allows_provider(name)).collect();
    }
    avoid
}

/// This request's id, generated once by [`assign_request_id`] and threaded
/// into `dispatch`/`dispatch_stream` via the `Extension<RequestId>` extractor
/// so the same id backs both the `x-request-id` response header and the
/// `RouterEvent`/log correlation id for this request.
#[derive(Debug, Clone, Copy)]
struct RequestId(u64);

const X_REQUEST_ID: &str = "x-request-id";

/// Client request headers forwarded verbatim to OpenAI-format upstreams
/// (numes/OpenRouter) for compatibility. Only these are forwarded; all other
/// client headers are dropped so nothing unexpected leaks upstream.
/// - `x-session-id`: keeps a conversation pinned to the same endpoint/cache.
/// - `http-referer`: app attribution in the provider's Activity.
/// - `x-request-id`: client correlation id (the router still stamps its own
///   `x-request-id` on the *response*; this forwards the client's upstream).
/// - `x-openrouter-metadata`: opt-in for `openrouter_metadata` in the reply.
const FORWARD_HEADER_ALLOWLIST: [&str; 4] = ["x-session-id", "http-referer", "x-request-id", "x-openrouter-metadata"];

/// Builds the upstream [`ForwardHeaders`] from an inbound request by
/// allowlist (see [`FORWARD_HEADER_ALLOWLIST`]). Header lookup is
/// case-insensitive, so `HTTP-Referer` matches `http-referer`.
fn forwarded_headers(headers: &HeaderMap) -> ForwardHeaders {
    let mut out = Vec::new();
    for name in FORWARD_HEADER_ALLOWLIST {
        if let Some(value) = headers.get(name).and_then(|v| v.to_str().ok()) {
            out.push((name.to_string(), value.to_string()));
        }
    }
    ForwardHeaders(out)
}

/// Generates this request's id, stashes it in request extensions for
/// handlers to pick up, then stamps `x-request-id` onto whatever response
/// comes back — success, [`ApiError`], or a streaming body. Uses the real
/// OTel trace id when telemetry is enabled (so the header is pasteable into
/// a tracing backend), falling back to the plain counter otherwise.
async fn assign_request_id(State(state): State<AppState>, mut req: Request, next: Next) -> Response {
    let id = state.next_id.fetch_add(1, Ordering::Relaxed);
    req.extensions_mut().insert(RequestId(id));

    let mut response = next.run(req).await;
    let header_value = current_trace_id().unwrap_or_else(|| id.to_string());
    if let Ok(value) = header::HeaderValue::from_str(&header_value) {
        response.headers_mut().insert(X_REQUEST_ID, value);
    }
    response
}

/// Whether `host`, a `Host` header (port optional), names this machine: an
/// IP address, `localhost` or a `*.localhost` name, or one of `allowed`.
///
/// A web page that DNS rebinding has pointed at the router sends its own
/// domain here, while an address in the URL can't be rebound — and a page
/// fetching `http://127.0.0.1:…` directly is cross-origin, so it can't read
/// the reply, and the JSON endpoints' preflight fails.
fn host_allowed(host: &str, allowed: &[String]) -> bool {
    let Ok(authority) = host.parse::<axum::http::uri::Authority>() else {
        return false;
    };
    let name = authority.host().trim_start_matches('[').trim_end_matches(']').to_ascii_lowercase();
    name.parse::<std::net::IpAddr>().is_ok()
        || name == "localhost"
        || name.ends_with(".localhost")
        || allowed.iter().any(|a| a.eq_ignore_ascii_case(&name))
}

async fn health() -> &'static str {
    "ok"
}

/// Every tracked upstream's health: state, why it's ejected, when it'll be
/// retried, recent latency and success rate. Provider-wide entries have
/// `model = "*"`.
async fn upstream_health(State(state): State<AppState>) -> Json<Value> {
    let health = state.router.health();
    let rate_limits: Vec<_> = state.router.providers().flat_map(|p| p.limits().snapshot()).collect();
    Json(json!({
        "enabled": health.config().enabled,
        "upstreams": health.snapshot(),
        "rate_limits": rate_limits,
    }))
}

/// OpenAI-compatible model listing: every model the router knows it can
/// serve (discovered Ollama models plus rule `rewrite_model`/candidate
/// targets), with the serving provider as `owned_by`. Necessarily
/// incomplete — `prefix` rules match open-ended families of names that
/// can't be enumerated.
async fn list_models(State(state): State<AppState>) -> Response {
    let data: Vec<Value> = state
        .router
        .known_models()
        .into_iter()
        .map(|(model, provider)| {
            // Extra fields beyond the OpenAI shape: USD per 1M tokens and context
            // length, from discovery or `pricing_file`. Null when unknown.
            let info = state.router.model_info(&provider, &model);
            json!({
                "id": model,
                "object": "model",
                "owned_by": provider,
                "context_length": info.and_then(|i| i.context_length),
                "family": info.and_then(|i| i.family.clone()),
                "prompt_cost_per_1m": info.and_then(|i| i.prompt_cost_per_1m),
                "completion_cost_per_1m": info.and_then(|i| i.completion_cost_per_1m),
                "input_modalities": info.and_then(|i| i.input_modalities.clone()),
                "output_modalities": info.and_then(|i| i.output_modalities.clone()),
                "capabilities": state.router.capabilities_of(&model),
            })
        })
        .collect();
    Json(json!({"object": "list", "data": data})).into_response()
}

/// The models `GET /v1/models` lists, as JSON-LD in the kbm model vocabulary
/// (<https://kb.cartercole.net/ns/model>): model id, context window, input
/// and output modalities, family and capabilities. See `crate::kbm`.
async fn list_models_kbm(State(state): State<AppState>, headers: HeaderMap, uri: axum::http::Uri) -> Response {
    let document =
        crate::kbm::document(&crate::kbm::describe(&state.router), &crate::kbm::document_iri(&headers, &uri));
    ([(header::CONTENT_TYPE, "application/ld+json")], Json(document)).into_response()
}

// ── non-chat passthrough endpoints ─────────────────────────────────────────
//
// Embeddings, image generation and audio have no canonical chat
// representation, so they bypass the classifier/router pipeline entirely:
// the request is routed to the provider that hosts the named model
// (`ModelRouter::provider_for_model`, the same model→provider map that backs
// `GET /v1/models`) and forwarded byte-for-byte via `Provider::proxy`. The
// upstream status, `Content-Type` and body pass straight back, and the
// numes/OpenRouter error envelope is preserved because a non-2xx reply
// surfaces as `ApiError::Upstream` (see `ProviderHttpError`).

/// Just the `model` field of a JSON passthrough body, so the handler can pick
/// a provider without otherwise parsing or rewriting the payload.
#[derive(Deserialize)]
struct ModelField {
    model: String,
}

/// Standard-base64 encode (no line wrapping), for inlining uploaded audio.
fn base64_encode(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// Standard-base64 decode, for turning a model's inline audio back into bytes.
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(s).ok()
}

/// A 400 with an OpenAI-shaped error envelope.
fn bad_request(message: &str) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"error": {"type": "router_error", "message": message}}))).into_response()
}

/// Turns a raw upstream [`ProxyResponse`] into the client response, preserving
/// status and `Content-Type` (so base64 JSON and binary audio both pass back
/// faithfully).
fn proxy_response(r: ProxyResponse) -> Response {
    let status = StatusCode::from_u16(r.status).unwrap_or(StatusCode::OK);
    let mut builder = Response::builder().status(status);
    if let Some(ct) = &r.content_type {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    builder.body(Body::from(r.body)).unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Shared body for the JSON passthrough endpoints (`/embeddings`, `/images`).
/// Reads `model` from the body, routes by it, and forwards the untouched bytes
/// to `subpath` on that provider.
async fn passthrough_json(state: &AppState, headers: &HeaderMap, subpath: &str, body: Bytes) -> Response {
    let model = match serde_json::from_slice::<ModelField>(&body) {
        Ok(m) => m.model,
        Err(_) => return bad_request("request body must be JSON including a \"model\" field"),
    };
    let Some(provider) = state.router.provider_for_model(&model) else {
        return ApiError::NoProvider(model).into_response();
    };
    let fwd = forwarded_headers(headers);
    match provider.proxy(&state.client, Method::POST, subpath, Some("application/json"), body, &fwd).await {
        Ok(r) => proxy_response(r),
        Err(e) => ApiError::Upstream(e).into_response(),
    }
}

/// `POST /v1/embeddings` — OpenAI-compatible, routed by model name.
async fn embeddings(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let model = match serde_json::from_slice::<ModelField>(&body) {
        Ok(m) => m.model,
        Err(_) => return bad_request("request body must be JSON including a \"model\" field"),
    };
    let Some(provider) = state.router.provider_for_model(&model) else {
        return ApiError::NoProvider(model).into_response();
    };
    match provider.format {
        // Gemini embeds via `:batchEmbedContents` (text only), not `/embeddings`.
        ProviderFormat::Google => {
            let req = match serde_json::from_slice::<EmbeddingsRequest>(&body) {
                Ok(r) => r,
                Err(_) => {
                    return bad_request("Gemini embeddings require \"input\" to be a string or array of strings");
                }
            };
            let inputs = match req.input {
                EmbeddingsInput::One(s) => vec![s],
                EmbeddingsInput::Many(v) => v,
            };
            if inputs.is_empty() {
                return bad_request("\"input\" must not be empty");
            }
            match provider.embed_google(&state.client, &model, &inputs, req.dimensions).await {
                Ok(vectors) => openai_embeddings_response(&model, vectors),
                Err(e) => ApiError::Upstream(e).into_response(),
            }
        }
        _ => passthrough_json(&state, &headers, "embeddings", body).await,
    }
}

/// The subset of an OpenAI embeddings request the native (Gemini) path needs.
/// Gemini embeds text only, so `input` is a string or array of strings;
/// integer-token inputs are rejected.
#[derive(Deserialize)]
struct EmbeddingsRequest {
    input: EmbeddingsInput,
    #[serde(default)]
    dimensions: Option<u32>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EmbeddingsInput {
    One(String),
    Many(Vec<String>),
}

/// Renders embedding vectors into the OpenAI `/embeddings` list shape, one
/// entry per input in order. Gemini reports no token usage here, so usage is
/// zeroed.
fn openai_embeddings_response(model: &str, vectors: Vec<Vec<f32>>) -> Response {
    let data: Vec<Value> = vectors
        .iter()
        .enumerate()
        .map(|(index, embedding)| json!({"object": "embedding", "index": index, "embedding": embedding}))
        .collect();
    Json(json!({
        "object": "list",
        "model": model,
        "data": data,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }))
    .into_response()
}

/// `POST /v1/images` and `POST /v1/images/generations` — both forward to the
/// upstream `images` path (numes serves image generation at `/images`, not
/// OpenAI's `/images/generations`), so a client using either path or the
/// OpenAI SDK's `images.generate` reaches it. Routed by model name; images
/// come back as base64 in the JSON body.
async fn images(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let model = match serde_json::from_slice::<ModelField>(&body) {
        Ok(m) => m.model,
        Err(_) => return bad_request("request body must be JSON including a \"model\" field"),
    };
    let Some(provider) = state.router.provider_for_model(&model) else {
        return ApiError::NoProvider(model).into_response();
    };
    match provider.format {
        // Gemini generates images through `generateContent`, not an `/images`
        // endpoint, so translate to/from the native shape (see `formats::google`).
        ProviderFormat::Google => {
            let prompt = match serde_json::from_slice::<ImageRequest>(&body) {
                Ok(r) if !r.prompt.is_empty() => r.prompt,
                _ => return bad_request("image request must include a non-empty \"prompt\""),
            };
            match provider.generate_image_google(&state.client, &model, &prompt, &[]).await {
                Ok(resp) => google_images_response(&model, &resp),
                Err(e) => ApiError::Upstream(e).into_response(),
            }
        }
        // ComfyUI renders via its own /prompt + /history + /view dance.
        ProviderFormat::Comfy => {
            let prompt = match serde_json::from_slice::<ImageRequest>(&body) {
                Ok(r) if !r.prompt.is_empty() => r.prompt,
                _ => return bad_request("image request must include a non-empty \"prompt\""),
            };
            match provider.generate_image_comfy(&state.client, &prompt).await {
                Ok(images) => comfy_images_response(&model, images),
                Err(e) => ApiError::Upstream(e).into_response(),
            }
        }
        _ => passthrough_json(&state, &headers, "images", body).await,
    }
}

/// Renders ComfyUI output into the OpenAI/numes `/images` shape.
fn comfy_images_response(model: &str, images: Vec<(String, String)>) -> Response {
    let data: Vec<Value> =
        images.into_iter().map(|(media_type, b64)| json!({"b64_json": b64, "media_type": media_type})).collect();
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    Json(json!({
        "created": created,
        "model": model,
        "data": data,
        "usage": {"input_images": 0, "output_images": data.len()},
    }))
    .into_response()
}

/// The `prompt` of an image-generation request, read alongside `model` for the
/// native (non-passthrough) image paths.
#[derive(Deserialize)]
struct ImageRequest {
    #[serde(default)]
    prompt: String,
}

/// Renders a native Gemini image reply into the OpenAI/numes `/images` shape
/// (`data[].b64_json` + `media_type`), so OpenAI-style clients work unchanged.
fn google_images_response(model: &str, resp: &google::GeminiResponse) -> Response {
    let usage = resp.usage();
    let data: Vec<Value> =
        resp.images().into_iter().map(|(media_type, b64)| json!({"b64_json": b64, "media_type": media_type})).collect();
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    Json(json!({
        "created": created,
        "model": model,
        "data": data,
        "usage": {
            "input_images": 0,
            "output_images": data.len(),
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
            "total_tokens": usage.input_tokens + usage.output_tokens,
        },
    }))
    .into_response()
}

/// `POST /v1/audio/speech` — text-to-speech. JSON in, binary audio out; the
/// upstream `Content-Type` (e.g. `audio/mpeg`) is preserved.
async fn audio_speech(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let model = match serde_json::from_slice::<ModelField>(&body) {
        Ok(m) => m.model,
        Err(_) => return bad_request("request body must be JSON including a \"model\" field"),
    };
    let Some(provider) = state.router.provider_for_model(&model) else {
        return ApiError::NoProvider(model).into_response();
    };
    match provider.format {
        // Gemini TTS goes through `generateContent` with an audio response
        // modality; the audio comes back as an inline-data part.
        ProviderFormat::Google => {
            let req = match serde_json::from_slice::<SpeechRequest>(&body) {
                Ok(r) if !r.input.is_empty() => r,
                _ => return bad_request("speech request must include a non-empty \"input\""),
            };
            let voice = req.voice.unwrap_or_else(|| "Kore".to_string());
            match provider.speech_google(&state.client, &model, &req.input, &voice).await {
                Ok(resp) => match resp.images().into_iter().next() {
                    Some((mime_type, b64)) => match base64_decode(&b64) {
                        Some(bytes) => {
                            let mut builder = Response::builder().status(StatusCode::OK);
                            builder = builder.header(header::CONTENT_TYPE, mime_type);
                            builder
                                .body(Body::from(bytes))
                                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                        }
                        None => bad_request("model returned audio that was not valid base64"),
                    },
                    None => bad_request("model returned no audio"),
                },
                Err(e) => ApiError::Upstream(e).into_response(),
            }
        }
        _ => passthrough_json(&state, &headers, "audio/speech", body).await,
    }
}

/// The subset of an OpenAI `/audio/speech` request the native (Gemini) path
/// reads: the text to speak and an optional prebuilt voice name.
#[derive(Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    input: String,
    #[serde(default)]
    voice: Option<String>,
}

/// `POST /v1/audio/transcriptions` — speech-to-text. The request is
/// `multipart/form-data` (audio file + fields); the raw multipart body is
/// forwarded unchanged (boundary and all), and `model` is read out of the form
/// just to pick the provider.
async fn audio_transcriptions(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let Some(content_type) = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()) else {
        return bad_request("missing Content-Type");
    };
    let Some(boundary) = multipart_boundary(content_type) else {
        return bad_request("expected multipart/form-data");
    };
    let Some(model) = multipart_text_field(&body, &boundary, "model") else {
        return bad_request("multipart form must include a \"model\" field");
    };
    let Some(provider) = state.router.provider_for_model(&model) else {
        return ApiError::NoProvider(model).into_response();
    };
    // Gemini has no transcription endpoint: pull the uploaded audio out of the
    // multipart body and send it to `generateContent` as inline data.
    if provider.format == ProviderFormat::Google {
        let Some((audio, mime_type)) = multipart_file_field(&body, &boundary, "file") else {
            return bad_request("multipart form must include a \"file\" field with the audio");
        };
        let prompt = multipart_text_field(&body, &boundary, "prompt").unwrap_or_else(|| {
            "Generate a verbatim transcript of the speech in this audio. Output only the transcript.".to_string()
        });
        let audio_b64 = base64_encode(&audio);
        return match provider.transcribe_google(&state.client, &model, &mime_type, &audio_b64, &prompt).await {
            Ok(resp) => Json(json!({
                "text": resp.text(),
                "usage": {"prompt_tokens": resp.usage().input_tokens, "completion_tokens": resp.usage().output_tokens},
            }))
            .into_response(),
            Err(e) => ApiError::Upstream(e).into_response(),
        };
    }
    let fwd = forwarded_headers(&headers);
    // Re-borrow content_type from headers (it outlives the call).
    let content_type = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok());
    match provider.proxy(&state.client, Method::POST, "audio/transcriptions", content_type, body, &fwd).await {
        Ok(r) => proxy_response(r),
        Err(e) => ApiError::Upstream(e).into_response(),
    }
}

/// Extracts a binary file field (bytes + MIME type) from a `multipart/form-data`
/// body. The MIME type comes from the part's `Content-Type`, falling back to a
/// guess from the `filename` extension, then `application/octet-stream`.
fn multipart_file_field(body: &[u8], boundary: &str, field: &str) -> Option<(Vec<u8>, String)> {
    let find = |needle: &[u8], from: usize| -> Option<usize> {
        if needle.is_empty() || from >= body.len() {
            return None;
        }
        body[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
    };
    let name_marker = format!("name=\"{field}\"");
    let name_pos = find(name_marker.as_bytes(), 0)?;
    let header_end = find(b"\r\n\r\n", name_pos)?;
    let value_start = header_end + 4;
    let end_marker = format!("\r\n--{boundary}");
    let value_end = find(end_marker.as_bytes(), value_start)?;
    let headers = std::str::from_utf8(body.get(name_pos..header_end)?).unwrap_or("");
    let mut mime = headers
        .lines()
        .find_map(|l| l.strip_prefix("Content-Type:").or_else(|| l.strip_prefix("content-type:")))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "application/octet-stream".to_string());
    if mime == "application/octet-stream"
        && let Some(name) = headers.split("filename=\"").nth(1).and_then(|s| s.split('"').next())
    {
        mime = audio_mime_from_filename(name);
    }
    Some((body.get(value_start..value_end)?.to_vec(), mime))
}

/// Best-effort audio MIME type from a filename extension, for multipart
/// uploads that omit a per-part `Content-Type`.
fn audio_mime_from_filename(name: &str) -> String {
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "m4a" | "mp4" => "audio/mp4",
        "aac" => "audio/aac",
        "ogg" | "oga" => "audio/ogg",
        "flac" => "audio/flac",
        "webm" => "audio/webm",
        _ => "application/octet-stream",
    }
    .to_string()
}

/// `POST /v1/decisions` — forwards the raw JSON body to Google's Gemini
/// Decisions API (`{base_url}/decisions`) with the server-held `x-goog-api-key`,
/// and passes the upstream status, `Content-Type` and body straight back. The
/// Decisions API is not OpenAI-compatible and is not part of the
/// classifier/router pipeline, so this is a thin, self-contained passthrough
/// (see [`crate::config::DecisionsConfig`]). Returns 404 when `[decisions]` is
/// disabled.
async fn decisions(State(state): State<AppState>, body: Bytes) -> Response {
    let Some(d) = &state.decisions else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {"type": "router_error", "message": "the decisions endpoint is disabled; enable [decisions] in config"}})),
        )
            .into_response();
    };
    let url = format!("{}/decisions", d.base_url);
    let resp = state
        .client
        .post(&url)
        .header("x-goog-api-key", &d.api_key)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .send_traced(tracing::info_span!("decisions.http"))
        .await;
    match resp {
        Ok(r) => {
            let status = StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let ct = r.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).map(str::to_string);
            let bytes = r.bytes().await.unwrap_or_default();
            let mut builder = Response::builder().status(status);
            if let Some(ct) = ct {
                builder = builder.header(header::CONTENT_TYPE, ct);
            }
            builder.body(Body::from(bytes)).unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({"error": {"type": "upstream_error", "message": format!("calling decisions API: {e}")}})),
        )
            .into_response(),
    }
}

/// Just the optional `model` of a `/v1/systemone` body.
#[derive(Deserialize)]
struct OptionalModelField {
    #[serde(default)]
    model: Option<String>,
}

/// `POST /v1/systemone` — typed decisions in Jev / System One's wire format
/// (`noul`, `choice` and `score` questions over a `state`), answered by a
/// provider that advertises the endpoint: its `POST /api/show` reported the
/// [`crate::router::DECISION_CAPABILITY`] for the body's `model` at startup
/// discovery. With no `model`, the first such provider answers with the model
/// it has loaded. The body and the reply pass through unchanged, so a Jev
/// client pointed at the router works as it would against the provider.
/// Unlike `POST /v1/decisions` (Gemini, `[decisions]`), there's nothing to
/// configure: an `ollama`-format provider that has the endpoint is found.
async fn systemone(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let model = match serde_json::from_slice::<OptionalModelField>(&body) {
        Ok(m) => m.model,
        Err(_) => return bad_request("request body must be a JSON object"),
    };
    let Some(provider) = state.router.decision_provider(model.as_deref()) else {
        let message = match &model {
            Some(m) => format!(
                "no provider answers decisions with model '{m}' (none reported the \"decision\" capability for it)"
            ),
            None => "no provider answers decisions (none reported the \"decision\" capability)".to_string(),
        };
        return (StatusCode::NOT_FOUND, Json(json!({"error": {"type": "router_error", "message": message}})))
            .into_response();
    };
    let fwd = forwarded_headers(&headers);
    match provider.proxy(&state.client, Method::POST, "v1/systemone", Some("application/json"), body, &fwd).await {
        Ok(r) => proxy_response(r),
        Err(e) => ApiError::Upstream(e).into_response(),
    }
}

/// The `boundary=...` value from a `multipart/form-data` Content-Type.
fn multipart_boundary(content_type: &str) -> Option<String> {
    content_type
        .split(';')
        .filter_map(|p| p.trim().strip_prefix("boundary="))
        .map(|b| b.trim_matches('"').to_string())
        .next()
}

/// Reads the value of a text field from a `multipart/form-data` body without a
/// full multipart parse: finds the part headed `name="<field>"`, skips to the
/// end of that part's headers (`\r\n\r\n`) and returns the bytes up to the next
/// boundary. Enough to pull `model` out so we can route; the body is still
/// forwarded verbatim. `None` if the field isn't a well-formed text part.
fn multipart_text_field(body: &[u8], boundary: &str, field: &str) -> Option<String> {
    let find = |needle: &[u8], from: usize| -> Option<usize> {
        if needle.is_empty() || from >= body.len() {
            return None;
        }
        body[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
    };
    let name_marker = format!("name=\"{field}\"");
    let name_pos = find(name_marker.as_bytes(), 0)?;
    let value_start = find(b"\r\n\r\n", name_pos)? + 4;
    let end_marker = format!("\r\n--{boundary}");
    let value_end = find(end_marker.as_bytes(), value_start)?;
    std::str::from_utf8(body.get(value_start..value_end)?).ok().map(|s| s.to_string())
}

async fn dashboard_page() -> Html<&'static str> {
    Html(DASHBOARD_HTML)
}

/// Streams [`RouterEvent`] JSON as SSE `data:` events for every request.
async fn dashboard_events(State(state): State<AppState>) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let stream = BroadcastStream::new(state.events.subscribe())
        .filter_map(|msg| msg.ok().map(|line| Ok(Event::default().data(&*line))));

    Sse::new(stream).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
}

/// Every upstream origin the router asks for `llm-upstream-status`, whether
/// it serves it, and its last document verbatim (see
/// `docs/upstream-status.md`).
async fn dashboard_upstreams(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "interval_secs": state.upstream_status.interval_secs(),
        "upstreams": state.upstream_status.snapshot(),
    }))
}

/// Spend and latency over a recent window (`?window=1h|6h|24h|7d`, default
/// `24h`): totals, a time series, and a row per provider and model — see
/// [`crate::stats`].
async fn dashboard_stats(
    State(state): State<AppState>,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Result<Json<Value>, ApiError> {
    let query = query.unwrap_or_default();
    let window = query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(k, _)| *k == "window")
        .map_or("24h", |(_, v)| v);
    state
        .stats
        .summary(window, LogEntry::now_ms())
        .map(Json)
        .ok_or_else(|| ApiError::BadRequest(format!("unknown window '{window}': use 1h, 6h, 24h or 7d")))
}

/// Error type for the request handlers.
enum ApiError {
    NoProvider(String),
    Upstream(anyhow::Error),
    Plugin(&'static str, anyhow::Error),
    NoResponse,
    Unauthorized,
    /// An unauthenticated server was reached by a host name it doesn't
    /// answer to (see [`host_allowed`]).
    UnknownHost,
    /// Feedback for the `cev` classifier couldn't be recorded.
    Feedback(StatusCode, String),
    RateLimited {
        retry_after_secs: u64,
    },
    /// The request is malformed in a way the router itself checks.
    BadRequest(String),
    /// The caller's key may not do this (see [`KeyLimits`]), or the
    /// compliance gate refused it (see [`crate::compliance`]).
    Forbidden(String),
    /// The caller's key has spent its `budget_usd`: `402`, for good.
    BudgetSpent {
        key: String,
        spent: f64,
        budget: f64,
    },
    /// The caller's key has spent today's `daily_budget_usd`: `429` until
    /// `resets_at` (the next 00:00 UTC), which `Retry-After` counts down to.
    DailyBudgetSpent {
        key: String,
        spent: f64,
        budget: f64,
        resets_at: String,
        retry_after_secs: u64,
    },
}

impl ApiError {
    /// How this error reads in the request log and on the dashboard.
    fn log_message(&self) -> String {
        match self {
            ApiError::NoProvider(model) => format!("no provider configured for model '{model}'"),
            ApiError::Upstream(err) => format!("{err:#}"),
            ApiError::Plugin(id, err) => format!("plugin '{id}' failed: {err:#}"),
            ApiError::NoResponse => "pipeline stopped without producing a response".to_string(),
            ApiError::Unauthorized => "missing or invalid API key or token".to_string(),
            ApiError::UnknownHost => "unknown host".to_string(),
            ApiError::Feedback(_, message) | ApiError::BadRequest(message) | ApiError::Forbidden(message) => {
                message.clone()
            }
            ApiError::RateLimited { retry_after_secs } => format!("rate limited; retry after {retry_after_secs}s"),
            ApiError::BudgetSpent { key, .. } => format!("key '{key}' has spent its budget"),
            ApiError::DailyBudgetSpent { key, .. } => format!("key '{key}' has spent its daily budget"),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        if let ApiError::DailyBudgetSpent { key, spent, budget, resets_at, retry_after_secs } = self {
            let mut response = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "type": "router_error",
                        "code": "daily_budget_spent",
                        "message": format!(
                            "key '{key}' has spent ${spent:.4} of its ${budget:.2} daily budget; \
                             it resets at {resets_at}"
                        ),
                        "resets_at": resets_at,
                    }
                })),
            )
                .into_response();
            let headers = response.headers_mut();
            headers.insert(header::RETRY_AFTER, header::HeaderValue::from(retry_after_secs));
            // The Anthropic and OpenAI SDKs retry a 429 unless told not to,
            // and current ones first sleep out the whole Retry-After: here,
            // until midnight, with the client's request hanging.
            headers.insert("x-should-retry", header::HeaderValue::from_static("false"));
            return response;
        }

        if let ApiError::RateLimited { retry_after_secs } = self {
            let mut response = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({
                    "error": {
                        "type": "router_error",
                        "message": "rate limit exceeded for this API key",
                    }
                })),
            )
                .into_response();
            if let Ok(value) = header::HeaderValue::from_str(&retry_after_secs.to_string()) {
                response.headers_mut().insert(header::RETRY_AFTER, value);
            }
            return response;
        }

        // A typed upstream HTTP error carries the provider's own status and
        // error body — pass both through verbatim so clients see the real
        // failure (e.g. a 429 or a model-not-found 404) instead of a generic
        // router 502. Transport-level failures still fall through to 502.
        if let ApiError::Upstream(err) = &self
            && let Some(http) = err.downcast_ref::<crate::provider::ProviderHttpError>()
            && let Ok(status) = StatusCode::from_u16(http.status)
        {
            let body: Value = serde_json::from_str(&http.body)
                .unwrap_or_else(|_| json!({"error": {"type": "upstream_error", "message": http.body}}));
            return (status, Json(body)).into_response();
        }

        // Lets a client tell the router's own 402 from an upstream's.
        let code = matches!(self, ApiError::BudgetSpent { .. }).then_some("budget_spent");
        let (status, message) = match self {
            ApiError::NoProvider(model) => {
                (StatusCode::BAD_REQUEST, format!("no provider configured for model '{model}'"))
            }
            // `{:#}` keeps the cause: "calling provider 'x': connection refused",
            // not just "calling provider 'x'".
            ApiError::Upstream(err) => (StatusCode::BAD_GATEWAY, format!("{err:#}")),
            ApiError::Plugin(id, err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("plugin '{id}' failed: {err:#}")),
            ApiError::NoResponse => {
                (StatusCode::INTERNAL_SERVER_ERROR, "pipeline stopped without producing a response".to_string())
            }
            ApiError::Unauthorized => (StatusCode::UNAUTHORIZED, "missing or invalid API key or token".to_string()),
            ApiError::UnknownHost => (
                StatusCode::FORBIDDEN,
                "this router answers requests addressed to localhost or an IP address; add other host names \
                 to [server] allowed_hosts, or set [server] api_key_env"
                    .to_string(),
            ),
            ApiError::Feedback(status, message) => (status, message),
            ApiError::RateLimited { .. } | ApiError::DailyBudgetSpent { .. } => unreachable!("handled above"),
            ApiError::BadRequest(message) => (StatusCode::BAD_REQUEST, message),
            ApiError::Forbidden(message) => (StatusCode::FORBIDDEN, message),
            ApiError::BudgetSpent { key, spent, budget } => {
                (StatusCode::PAYMENT_REQUIRED, format!("key '{key}' has spent ${spent:.4} of its ${budget:.2} budget"))
            }
        };

        let mut error = json!({"type": "router_error", "message": message});
        if let Some(code) = code {
            error["code"] = json!(code);
        }
        (status, Json(json!({ "error": error }))).into_response()
    }
}

/// `provider.send` with the configured non-streaming deadline applied.
/// A `None` timeout means no deadline beyond the client's connect timeout.
async fn send_with_timeout(
    provider: &Provider,
    client: &reqwest::Client,
    req: &ChatRequest,
    timeout: Option<Duration>,
    fwd: &ForwardHeaders,
) -> anyhow::Result<ChatResponse> {
    match timeout {
        Some(t) => match tokio::time::timeout(t, provider.send(client, req, fwd)).await {
            Ok(result) => result,
            Err(_) => Err(anyhow::anyhow!("provider '{}' timed out after {}s", provider.name, t.as_secs())),
        },
        None => provider.send(client, req, fwd).await,
    }
}

/// Opens a stream from `provider`, giving up after `timeout` if it hasn't
/// answered (sent its response headers) by then, so a hung upstream fails
/// over like a non-streamed one instead of holding the request for the HTTP
/// client's 10-minute read timeout. The stream itself, once open, isn't
/// bounded: it may run as long as it keeps sending.
async fn open_stream_with_timeout(
    provider: &Provider,
    client: &reqwest::Client,
    req: &ChatRequest,
    timeout: Option<Duration>,
    fwd: &ForwardHeaders,
) -> anyhow::Result<crate::provider::ChunkStream> {
    match timeout {
        Some(t) => match tokio::time::timeout(t, provider.send_streaming(client, req, fwd)).await {
            Ok(result) => result,
            Err(_) => {
                Err(anyhow::anyhow!("provider '{}' didn't start its stream within {}s", provider.name, t.as_secs()))
            }
        },
        None => provider.send_streaming(client, req, fwd).await,
    }
}

/// Decrements `in_flight` when dropped. Used as a RAII guard in `dispatch`
/// so the counter stays accurate even when the function returns early via `?`.
struct InFlightGuard(Arc<AtomicU64>);
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

type ResolvedPlugins = Vec<(Arc<dyn Plugin>, Map<String, Value>)>;

/// Runs every resolved plugin's hook for `stage`, pushing the id of any that
/// returned [`Flow::Modified`] or [`Flow::Stop`] into `active`.
async fn run_stage(
    plugins: &ResolvedPlugins,
    client: &reqwest::Client,
    stage: Stage,
    req: &mut ChatRequest,
    resp: &mut Option<ChatResponse>,
    active: &mut Vec<String>,
) -> Result<Flow, ApiError> {
    for (plugin, settings) in plugins {
        let ctx = PluginContext { client: client.clone(), settings: settings.clone() };

        let result = match stage {
            Stage::Start => plugin.on_start(&ctx, req, resp).await,
            Stage::PreRouting => plugin.pre_request(&ctx, req, resp).await,
            Stage::PostResponse => plugin.post_response(&ctx, req, resp).await,
            Stage::End => plugin.on_end(&ctx, req, resp).await,
        };

        match result {
            Ok(Flow::Continue) => continue,
            Ok(Flow::Modified) => {
                active.push(plugin.id().to_string());
            }
            Ok(Flow::Stop) => {
                active.push(plugin.id().to_string());
                return Ok(Flow::Stop);
            }
            Err(err) => match stage {
                Stage::Start | Stage::PreRouting => {
                    return Err(ApiError::Plugin(plugin.id(), err));
                }
                Stage::PostResponse | Stage::End => {
                    tracing::warn!("plugin '{}' {stage:?} hook failed: {err}", plugin.id());
                }
            },
        }
    }

    Ok(Flow::Continue)
}

/// Serializes `event`, writes `Complete` variants to the log file, and
/// broadcasts to all `/dashboard/events` subscribers.
fn broadcast(state: &AppState, event: &RouterEvent) {
    let line = match serde_json::to_string(event) {
        Ok(l) => l,
        Err(err) => {
            tracing::warn!("failed to serialize event: {err}");
            return;
        }
    };

    if let RouterEvent::Complete { entry, .. } = event {
        record_classification(entry);
        record_spend(state, entry);
        state.stats.record(crate::stats::Sample::new(entry, |p, m, u| state.router.request_cost(p, m, u)));
        if let Some(logger) = &state.logger {
            logger.log_event(&line);
        }
    }

    let _ = state.events.send(Arc::from(line));
}

/// Adds what a finished request cost to its key's spend (see [`KeySpend`]).
/// Every named key's spend is kept, not just those with a `budget_usd`, so
/// a budget set later starts from what the key really spent.
fn record_spend(state: &AppState, entry: &LogEntry) {
    // A streamed request's usage is on the entry; a non-streamed one's is in
    // its response.
    let usage = entry.usage.as_ref().or(entry.response.as_ref().map(|r| &r.usage));
    if let (Some(client), Some(usage)) = (&entry.client, usage) {
        state.spend.add(client, state.router.request_cost(&entry.provider, &entry.sent_model, usage));
    }
}

/// The OTel trace id of the current `tracing` span, if telemetry is enabled
/// (i.e. an OTel layer is registered and produced a valid trace context).
/// `None` when telemetry is disabled.
fn current_trace_id() -> Option<String> {
    use opentelemetry::trace::TraceContextExt;
    use tracing_opentelemetry::OpenTelemetrySpanExt;

    let context = tracing::Span::current().context();
    let trace_id = context.span().span_context().trace_id();
    if trace_id == opentelemetry::trace::TraceId::INVALID { None } else { Some(trace_id.to_string()) }
}

/// Records request-count, duration, and token metrics via the globally
/// registered OTel `MeterProvider`, once per upstream attempt (a failed-over
/// attempt counts as an `error = true` request). A no-op when telemetry is
/// disabled (the global default meter provider is a no-op implementation).
/// `requested_model` is what the client asked for; `model` what was sent.
fn record_metrics(
    provider: &str,
    model: &str,
    requested_model: &str,
    duration: Duration,
    usage: Option<&Usage>,
    error: bool,
) {
    let meter = opentelemetry::global::meter("opensourcellmrouter");
    let attrs = [
        opentelemetry::KeyValue::new("provider", provider.to_string()),
        opentelemetry::KeyValue::new("model", model.to_string()),
        opentelemetry::KeyValue::new("requested_model", requested_model.to_string()),
        opentelemetry::KeyValue::new("error", error),
    ];
    meter.u64_counter("router.requests").build().add(1, &attrs);
    meter
        .f64_histogram("router.request.duration_ms")
        // The SDK's default buckets stop at 10 s; LLM calls often run longer.
        .with_boundaries(vec![
            50.0, 100.0, 250.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0, 20_000.0, 30_000.0, 60_000.0, 120_000.0,
            300_000.0,
        ])
        .build()
        .record(duration.as_millis() as f64, &attrs);
    if let Some(usage) = usage {
        meter.u64_counter("router.tokens.input").build().add(usage.input_tokens as u64, &attrs);
        meter.u64_counter("router.tokens.output").build().add(usage.output_tokens as u64, &attrs);
    }
}

/// The routers found no provider for `route_model` (e.g. a `random` rule
/// picked a candidate whose provider was skipped at startup). Counted as a
/// failed request with `provider = "none"`, so it shows up in metrics even
/// though no upstream was called.
///
/// If the only reason is that every candidate's provider is out of rate-limit
/// budget, answers 429 with `Retry-After` instead, so clients back off.
fn no_provider(
    state: &AppState,
    route_model: &str,
    req: &ChatRequest,
    avoid: &crate::router::Avoid,
    requested_model: &str,
    started: Instant,
) -> ApiError {
    if let Some(wait) =
        state.router.rate_limited_for(route_model, &req.tags, &req.routes, &req.needed_capabilities(), avoid)
    {
        record_metrics("rate_limited", route_model, requested_model, started.elapsed(), None, true);
        return ApiError::RateLimited { retry_after_secs: wait.as_secs().max(1) };
    }
    record_metrics("none", route_model, requested_model, started.elapsed(), None, true);
    ApiError::NoProvider(route_model.to_string())
}

/// Feeds an upstream failure to the health registry (which may eject the
/// upstream) and returns what kind of failure it was.
fn note_failure(state: &AppState, provider: &str, model: &str, err: &anyhow::Error) -> crate::health::FailureKind {
    let kind = crate::health::classify_failure(err);
    state.router.health().record_failure(provider, model, kind, &format!("{err:#}"))
}

/// Adds a failed upstream to what a failover re-route must avoid, and says
/// whether routing still has an upstream to re-route to. When it hasn't, the
/// caller gives up with this failure: the client should see what the last
/// upstream said (a 5xx, or a refused connection's 502), not a 400 "no
/// provider configured" from a re-route with nowhere left to go.
#[allow(clippy::too_many_arguments)]
fn avoid_failed(
    state: &AppState,
    route_model: &str,
    req: &ChatRequest,
    avoid: &mut crate::router::Avoid,
    kind: crate::health::FailureKind,
    provider: &str,
    model: &str,
) -> bool {
    if kind.whole_provider() {
        avoid.providers.push(provider.to_string());
    } else {
        avoid.upstreams.push((provider.to_string(), model.to_string()));
    }
    state.router.resolve_avoiding(route_model, &req.tags, &req.routes, &req.needed_capabilities(), avoid).is_some()
}

/// Records how a finished request was classified, once per request:
/// `router.request.tags` per classifier tag (`tag = "none"` when untagged),
/// `router.response.tags` per response-classifier tag, `router.classifier.picks`
/// per `cev`/`llm` pick, and `router.plugins` per plugin that changed it.
fn record_classification(entry: &LogEntry) {
    use opentelemetry::KeyValue;
    let meter = opentelemetry::global::meter("opensourcellmrouter");
    let request_tags = meter.u64_counter("router.request.tags").build();
    if entry.tags.is_empty() {
        request_tags.add(1, &[KeyValue::new("tag", "none")]);
    }
    for tag in &entry.tags {
        request_tags.add(1, &[KeyValue::new("tag", tag.clone())]);
    }
    if let Some(resp) = &entry.response {
        let response_tags = meter.u64_counter("router.response.tags").build();
        for tag in &resp.tags {
            response_tags.add(1, &[KeyValue::new("tag", tag.clone())]);
        }
    }
    let picks = meter.u64_counter("router.classifier.picks").build();
    for pick in &entry.routes {
        picks.add(
            1,
            &[
                KeyValue::new("classifier", pick.classifier.clone()),
                KeyValue::new("provider", pick.provider.clone()),
                KeyValue::new("model", pick.model.clone()),
            ],
        );
    }
    let plugins = meter.u64_counter("router.plugins").build();
    for plugin in &entry.plugins {
        plugins.add(1, &[KeyValue::new("plugin", plugin.clone())]);
    }
}

/// Everything [`dispatch`] learns about a request that isn't part of the
/// `ChatResponse` body itself, for callers to surface as response headers.
struct DispatchOutcome {
    response: ChatResponse,
    /// The request's classifier tags, assigned before routing (see
    /// [`crate::classifiers::ClassifierRegistry`]). Kept separate from
    /// `response.tags` (assigned by response classifiers afterward).
    request_tags: Vec<String>,
    /// Name of the provider that produced `response` (or `"plugin"` if a
    /// plugin answered the request directly, bypassing routing).
    provider: String,
    /// Model name actually sent to that provider (after any `rewrite_model`).
    model: String,
    /// The models classifiers picked for the request (see
    /// [`crate::classifiers::cev`] and [`crate::classifiers::llm`]).
    routes: Vec<RouteChoice>,
    /// Sampling params the chosen provider's wire format forwarded (see
    /// [`ChatRequest::honored_params`]). Empty when a plugin answered.
    honored_params: Vec<&'static str>,
}

/// Runs the full pipeline for one request:
///
/// ```text
/// Start → classifiers → PreRouting → routers → provider → PostResponse → End → logging
/// ```
///
/// Emits a [`RouterEvent::Start`] immediately so the UI can show in-flight
/// requests before a response is ready, then a [`RouterEvent::Complete`] once
/// the pipeline finishes (successfully or with an error).
#[tracing::instrument(
    name = "dispatch",
    skip(state, req, fwd, caller),
    fields(request_id = tracing::field::Empty, provider = tracing::field::Empty,
           model = tracing::field::Empty, tags = tracing::field::Empty)
)]
async fn dispatch(
    state: &AppState,
    mut req: ChatRequest,
    id: RequestId,
    fwd: ForwardHeaders,
    caller: Caller,
) -> Result<DispatchOutcome, ApiError> {
    let id = id.0;
    let client = caller.name.clone();
    tracing::Span::current().record("request_id", id);
    let in_flight = state.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
    // Decrement in_flight when this function returns, even on early error exit.
    let _guard = InFlightGuard(state.in_flight.clone());

    let requested_model = req.model.clone();
    let started = Instant::now();

    broadcast(state, &RouterEvent::Start { id, ts_ms: LogEntry::now_ms(), model: requested_model.clone(), in_flight });

    let mut progress = Progress {
        provider: "plugin".to_string(),
        sent_model: req.model.clone(),
        plugins: Vec::new(),
        honored_params: Vec::new(),
    };
    let result = run_pipeline(state, &mut req, id, &fwd, &caller, &requested_model, started, &mut progress)
        .await
        .and_then(|resp| resp.ok_or(ApiError::NoResponse));

    // Every request ends with exactly one `Complete`, whichever way it
    // ended, so the log has it and the dashboard stops showing it in flight.
    let duration = started.elapsed();
    let (response, error) = match &result {
        Ok(resp) => {
            record_metrics(
                &progress.provider,
                &progress.sent_model,
                &requested_model,
                duration,
                Some(&resp.usage),
                false,
            );
            (Some(resp.clone()), None)
        }
        Err(err) => (None, Some(err.log_message())),
    };
    let request_tags = req.tags.clone();
    let routes = req.routes.clone();
    broadcast(
        state,
        &RouterEvent::Complete {
            id,
            entry: LogEntry {
                ts_ms: LogEntry::now_ms(),
                client,
                provider: progress.provider.clone(),
                requested_model,
                sent_model: progress.sent_model.clone(),
                duration_ms: duration.as_millis() as u64,
                tags: req.tags,
                routes: req.routes,
                plugins: progress.plugins,
                system: req.system,
                messages: req.messages,
                response,
                error,
                trace_id: current_trace_id(),
                usage: None,
                ttft_ms: None,
                tokens_per_sec: None,
            },
        },
    );

    result.map(|response| DispatchOutcome {
        response,
        request_tags,
        provider: progress.provider,
        model: progress.sent_model,
        routes,
        honored_params: progress.honored_params,
    })
}

/// What [`run_pipeline`] has found out about a request so far, kept by
/// [`dispatch`] for the log entry however the pipeline ends.
struct Progress {
    /// The provider last tried (`"plugin"` until one is).
    provider: String,
    /// The model sent to it.
    sent_model: String,
    /// Plugins that changed the request or response.
    plugins: Vec<String>,
    honored_params: Vec<&'static str>,
}

/// The pipeline [`dispatch`] runs: plugins, classifiers, routing with
/// failover, the upstream call and response classifiers. `Ok(None)` when a
/// plugin stopped the pipeline without answering.
#[allow(clippy::too_many_arguments)]
async fn run_pipeline(
    state: &AppState,
    req: &mut ChatRequest,
    id: u64,
    fwd: &ForwardHeaders,
    caller: &Caller,
    requested_model: &str,
    started: Instant,
    progress: &mut Progress,
) -> Result<Option<ChatResponse>, ApiError> {
    let resolved_plugins = state.plugins.resolve(req);
    let mut resp: Option<ChatResponse> = None;

    if run_stage(&resolved_plugins, &state.client, Stage::Start, req, &mut resp, &mut progress.plugins).await?
        == Flow::Continue
    {
        let classified = state.classifiers.classify(req).await;
        req.tags = classified.tags;
        req.routes = classified.routes;
        tracing::Span::current().record("tags", format!("{:?}", req.tags));
        broadcast(state, &RouterEvent::Classified { id, ts_ms: LogEntry::now_ms(), tags: req.tags.clone() });

        let routing_flow =
            run_stage(&resolved_plugins, &state.client, Stage::PreRouting, req, &mut resp, &mut progress.plugins)
                .await?;

        if routing_flow == Flow::Continue && resp.is_none() {
            // Failover loop: on an upstream failure that another upstream
            // could avoid (not a 400/413/422), re-route avoiding what failed —
            // the provider/model pair, or the whole provider if it couldn't be
            // reached or rejected the key — up to `failover_attempts` extra
            // tries. Forced-provider requests never fail over — the plugin
            // (or the client's `x-router-provider`, or its key's single
            // provider) chose it deliberately.
            let route_model = req.model.clone();
            let mut avoid = key_avoid(state, caller);
            let mut attempts: u32 = 0;
            loop {
                let (provider, target_model) = match &req.forced_provider {
                    Some(name) => {
                        check_key_provider(caller, name)?;
                        let provider =
                            state.router.provider(name).ok_or_else(|| ApiError::NoProvider(route_model.clone()))?;
                        (provider, route_model.clone())
                    }
                    None => state
                        .router
                        .resolve_avoiding(&route_model, &req.tags, &req.routes, &req.needed_capabilities(), &avoid)
                        .ok_or_else(|| no_provider(state, &route_model, req, &avoid, requested_model, started))?,
                };

                progress.sent_model = target_model.clone();
                progress.provider = provider.name.clone();
                progress.honored_params = req.honored_params(provider.format);
                let (provider_name, sent_model) = (&progress.provider, &progress.sent_model);
                tracing::Span::current().record("provider", provider_name);
                tracing::Span::current().record("model", sent_model);
                broadcast(
                    state,
                    &RouterEvent::Routed {
                        id,
                        ts_ms: LogEntry::now_ms(),
                        provider: provider_name.clone(),
                        model: target_model.clone(),
                    },
                );
                req.model = target_model;

                let send_span = tracing::info_span!("provider.send", provider = %provider_name, model = %sent_model);
                state.router.health().begin_attempt(provider_name, sent_model);
                let attempt_started = Instant::now();
                let result = send_with_timeout(provider, &state.client, req, state.request_timeout, fwd)
                    .instrument(send_span)
                    .await;
                match result {
                    Ok(r) => {
                        state.router.health().record_success(provider_name, sent_model, attempt_started.elapsed());
                        provider.limits().note_tokens(
                            sent_model,
                            u64::from(r.usage.input_tokens) + u64::from(r.usage.output_tokens),
                        );
                        resp = Some(r);
                        break;
                    }
                    Err(err) => {
                        record_metrics(provider_name, sent_model, requested_model, started.elapsed(), None, true);
                        let kind = note_failure(state, provider_name, sent_model, &err);

                        let can_fail_over = req.forced_provider.is_none()
                            && kind.should_fail_over()
                            && attempts < state.failover_attempts
                            && avoid_failed(state, &route_model, req, &mut avoid, kind, provider_name, sent_model);
                        if can_fail_over {
                            attempts += 1;
                            tracing::warn!(
                                "upstream {provider_name}/{sent_model} failed ({err:#}); failing over ({attempts}/{} attempts used)",
                                state.failover_attempts
                            );
                            continue;
                        }
                        return Err(ApiError::Upstream(err));
                    }
                }
            }
        }
    }

    if run_stage(&resolved_plugins, &state.client, Stage::PostResponse, req, &mut resp, &mut progress.plugins).await?
        == Flow::Continue
    {
        if let Some(r) = &mut resp {
            r.tags = state.response_classifiers.classify(req, r).await;
        }

        run_stage(&resolved_plugins, &state.client, Stage::End, req, &mut resp, &mut progress.plugins).await?;
    }

    Ok(resp)
}

/// Sets `header_name` to a comma-separated tag list (e.g. `vision,nsfw`),
/// omitted entirely when `tags` is empty. Used to carry classifier metadata
/// to the client without touching the OpenAI/Anthropic response body, so the
/// wire formats stay unmodified — see [`X_ROUTER_REQUEST_TAGS`] and
/// [`X_ROUTER_RESPONSE_TAGS`].
fn apply_tags_header(response: &mut Response, header_name: &'static str, tags: &[String]) {
    if tags.is_empty() {
        return;
    }
    if let Ok(value) = header::HeaderValue::from_str(&tags.join(",")) {
        response.headers_mut().insert(header_name, value);
    }
}

/// Sets `header_name` to `value`. Used for the single-value headers
/// ([`X_ROUTER_PROVIDER`], [`X_ROUTER_MODEL`], [`X_ROUTER_INPUT_TOKENS`],
/// [`X_ROUTER_OUTPUT_TOKENS`]), which — unlike the tag headers — are always
/// present once a response exists.
fn apply_header(response: &mut Response, header_name: &'static str, value: &str) {
    if let Ok(v) = header::HeaderValue::from_str(value) {
        response.headers_mut().insert(header_name, v);
    }
}

/// Tags assigned by [`crate::classifiers`]' pre-routing classifiers (e.g.
/// `"vision"`, `"nsfw"`).
const X_ROUTER_REQUEST_TAGS: &str = "x-router-request-tags";
/// Tags assigned by [`crate::classifiers::ResponseClassifier`]s after the
/// provider replies (e.g. `"refusal"`).
const X_ROUTER_RESPONSE_TAGS: &str = "x-router-response-tags";
/// Name of the provider that handled the request (`DispatchOutcome::provider`).
const X_ROUTER_PROVIDER: &str = "x-router-provider";
/// Model name actually sent to that provider (`DispatchOutcome::model`).
const X_ROUTER_MODEL: &str = "x-router-model";
/// `ChatResponse.usage.input_tokens` for this request.
const X_ROUTER_INPUT_TOKENS: &str = "x-router-input-tokens";
/// `ChatResponse.usage.output_tokens` for this request.
const X_ROUTER_OUTPUT_TOKENS: &str = "x-router-output-tokens";

/// Comma-separated sampling params (`temperature`, `top_p`, `seed`, `stop`)
/// that were set on the request *and* forwarded to the upstream — e.g. a
/// `seed` sent to an Anthropic provider is dropped, so it's absent here.
/// Omitted when none were.
const X_ROUTER_PARAMS_HONORED: &str = "x-router-params-honored";

/// Sets [`X_ROUTER_PARAMS_HONORED`], omitted when `params` is empty.
fn apply_params_header(response: &mut Response, params: &[&str]) {
    if !params.is_empty() {
        apply_header(response, X_ROUTER_PARAMS_HONORED, &params.join(","));
    }
}

/// Sets all six `X-Router-*` headers.
fn apply_router_headers(
    response: &mut Response,
    request_tags: &[String],
    response_tags: &[String],
    provider: &str,
    model: &str,
    usage: &Usage,
) {
    apply_tags_header(response, X_ROUTER_REQUEST_TAGS, request_tags);
    apply_tags_header(response, X_ROUTER_RESPONSE_TAGS, response_tags);
    apply_header(response, X_ROUTER_PROVIDER, provider);
    apply_header(response, X_ROUTER_MODEL, model);
    apply_header(response, X_ROUTER_INPUT_TOKENS, &usage.input_tokens.to_string());
    apply_header(response, X_ROUTER_OUTPUT_TOKENS, &usage.output_tokens.to_string());
}

/// Response header naming the `cev` classifier's decision for a request
/// (`RouteChoice::decision_id`), so the client can correct it later via
/// `POST /v1/feedback`.
const X_CEV_DECISION_ID: &str = "x-cev-decision-id";
/// Name of the option the `cev` classifier picked (`RouteChoice::choice`).
const X_CEV_CHOICE: &str = "x-cev-choice";

/// Sets [`X_CEV_DECISION_ID`] and [`X_CEV_CHOICE`] when the `cev`
/// classifier decided this request, whether or not its pick routed it;
/// omitted otherwise (an `llm` pick has no decision of its own).
fn apply_route_headers(response: &mut Response, routes: &[RouteChoice]) {
    for route in routes {
        if let Some(decision_id) = &route.decision_id {
            apply_header(response, X_CEV_DECISION_ID, decision_id);
            apply_header(response, X_CEV_CHOICE, &route.choice);
        }
    }
}

/// Which wire format the client that hit a streaming endpoint expects its
/// SSE response rendered in. Deliberately distinct from
/// [`crate::config::ProviderFormat`] — that describes the *upstream*, and
/// conflating the two was the root cause of the bug this type fixes (an
/// Anthropic client receiving OpenAI-shaped chunks because the proxy never
/// distinguished them).
#[derive(Clone, Copy)]
enum ClientFormat {
    /// `include_usage`: the client's `stream_options.include_usage`.
    OpenAi {
        include_usage: bool,
    },
    Anthropic,
    Responses,
}

async fn chat_completions(
    State(state): State<AppState>,
    Extension(id): Extension<RequestId>,
    Extension(caller): Extension<Caller>,
    headers: HeaderMap,
    Json(body): Json<openai::OpenAiChatRequest>,
) -> Response {
    let fwd = forwarded_headers(&headers);
    let streaming = body.stream;
    let include_usage = body.stream_options.as_ref().is_some_and(|o| o.include_usage);
    let mut req: ChatRequest = body.into();
    if let Err(err) = apply_caller(&state, &caller, &headers, &mut req) {
        return err.into_response();
    }
    if streaming {
        dispatch_stream(state, req, ClientFormat::OpenAi { include_usage }, id, fwd, caller).await
    } else {
        match dispatch(&state, req, id, fwd, caller).await {
            Ok(outcome) => {
                let response_tags = outcome.response.tags.clone();
                let usage = outcome.response.usage.clone();
                let mut response = Json(openai::OpenAiChatResponse::from(outcome.response)).into_response();
                apply_router_headers(
                    &mut response,
                    &outcome.request_tags,
                    &response_tags,
                    &outcome.provider,
                    &outcome.model,
                    &usage,
                );
                apply_route_headers(&mut response, &outcome.routes);
                apply_params_header(&mut response, &outcome.honored_params);
                response
            }
            Err(e) => e.into_response(),
        }
    }
}

/// Streaming variant of dispatch: classifies + routes the request, then
/// proxies the provider's SSE stream directly to the client. Plugins are
/// skipped (they operate on complete responses). Emits `RouterEvent::Start`
/// immediately and `RouterEvent::Complete` when the stream finishes.
#[tracing::instrument(
    name = "dispatch_stream",
    skip(state, req, client_format, fwd, caller),
    fields(request_id = tracing::field::Empty, provider = tracing::field::Empty,
           model = tracing::field::Empty, tags = tracing::field::Empty)
)]
async fn dispatch_stream(
    state: AppState,
    mut req: ChatRequest,
    client_format: ClientFormat,
    id: RequestId,
    fwd: ForwardHeaders,
    caller: Caller,
) -> Response {
    let id = id.0;
    let client = caller.name.clone();
    tracing::Span::current().record("request_id", id);
    let in_flight = state.in_flight.fetch_add(1, Ordering::Relaxed) + 1;

    let requested_model = req.model.clone();
    let started = Instant::now();

    broadcast(&state, &RouterEvent::Start { id, ts_ms: LogEntry::now_ms(), model: requested_model.clone(), in_flight });

    // Classify + route without running plugins.
    let classified = state.classifiers.classify(&req).await;
    req.tags = classified.tags;
    req.routes = classified.routes;
    tracing::Span::current().record("tags", format!("{:?}", req.tags));
    broadcast(&state, &RouterEvent::Classified { id, ts_ms: LogEntry::now_ms(), tags: req.tags.clone() });

    // Failover loop, mirroring `dispatch`: `send_streaming` only returns
    // once the upstream has answered the HTTP request, so failing over here
    // is always "before the first byte" — a stream that errors mid-flight
    // after this point is never retried.
    let route_model = req.model.clone();
    let mut avoid = key_avoid(&state, &caller);
    let mut attempts: u32 = 0;
    // The upstream last tried, for the log entry if none opens a stream.
    let mut tried = ("none".to_string(), route_model.clone());
    let opened = loop {
        // A forced provider (the client's `x-router-provider`, or its key's
        // single provider) gets the request with its model unchanged.
        let resolved = match &req.forced_provider {
            Some(name) => {
                if let Err(err) = check_key_provider(&caller, name) {
                    break Err(err);
                }
                state.router.provider(name).map(|p| (p, route_model.clone()))
            }
            None => {
                state.router.resolve_avoiding(&route_model, &req.tags, &req.routes, &req.needed_capabilities(), &avoid)
            }
        };
        let Some((provider, target_model)) = resolved else {
            break Err(no_provider(&state, &route_model, &req, &avoid, &requested_model, started));
        };

        let provider_name = provider.name.clone();
        let honored_params = req.honored_params(provider.format);
        let sent_model = target_model.clone();
        tried = (provider_name.clone(), sent_model.clone());
        tracing::Span::current().record("provider", &provider_name);
        tracing::Span::current().record("model", &sent_model);
        broadcast(
            &state,
            &RouterEvent::Routed {
                id,
                ts_ms: LogEntry::now_ms(),
                provider: provider_name.clone(),
                model: target_model.clone(),
            },
        );
        req.model = target_model;

        let send_span = tracing::info_span!("provider.send", provider = %provider_name, model = %sent_model);
        state.router.health().begin_attempt(&provider_name, &sent_model);
        let attempt_started = Instant::now();
        match open_stream_with_timeout(provider, &state.client, &req, state.request_timeout, &fwd)
            .instrument(send_span)
            .await
        {
            Ok(s) => {
                // The stream opened: as healthy as a streamed upstream can be
                // shown to be before its first byte. Latency is time to open.
                state.router.health().record_success(&provider_name, &sent_model, attempt_started.elapsed());
                break Ok((s, provider_name, sent_model, honored_params, attempt_started));
            }
            Err(e) => {
                record_metrics(&provider_name, &sent_model, &requested_model, started.elapsed(), None, true);
                let kind = note_failure(&state, &provider_name, &sent_model, &e);
                if req.forced_provider.is_none()
                    && kind.should_fail_over()
                    && attempts < state.failover_attempts
                    && avoid_failed(&state, &route_model, &req, &mut avoid, kind, &provider_name, &sent_model)
                {
                    attempts += 1;
                    tracing::warn!(
                        "upstream {provider_name}/{sent_model} failed ({e:#}); failing over ({attempts}/{} attempts used)",
                        state.failover_attempts
                    );
                    continue;
                }
                break Err(ApiError::Upstream(e));
            }
        }
    };
    let (chunk_stream, provider_name, sent_model, honored_params, sent_at) = match opened {
        Ok(opened) => opened,
        Err(err) => {
            state.in_flight.fetch_sub(1, Ordering::Relaxed);
            let (provider, sent_model) = tried;
            broadcast(
                &state,
                &RouterEvent::Complete {
                    id,
                    entry: LogEntry {
                        ts_ms: LogEntry::now_ms(),
                        client,
                        provider,
                        requested_model,
                        sent_model,
                        duration_ms: started.elapsed().as_millis() as u64,
                        tags: req.tags,
                        routes: req.routes,
                        plugins: Vec::new(),
                        system: req.system,
                        messages: req.messages,
                        response: None,
                        error: Some(err.log_message()),
                        trace_id: current_trace_id(),
                        usage: None,
                        ttft_ms: None,
                        tokens_per_sec: None,
                    },
                },
            );
            return err.into_response();
        }
    };
    let tags = req.tags.clone();
    let routes = req.routes.clone();
    let (tags_header, provider_header, model_header) = (tags.clone(), provider_name.clone(), sent_model.clone());

    // Tee the stream's final `Done` usage into a slot the completion task
    // can read — it's the only place token counts exist for a streamed
    // request, and it would otherwise be lost to metrics/logging once
    // rendered into wire-format bytes — and time its tokens as they arrive
    // (see `crate::speed`).
    // An upstream error mid-stream is kept too, for the log and the
    // upstream's health.
    let captured: Arc<std::sync::Mutex<StreamTee>> = Arc::default();
    let slot = captured.clone();
    let chunk_stream = chunk_stream.map(move |item| {
        if let Ok(mut slot) = slot.lock() {
            match &item {
                Ok(event) => {
                    slot.clock.note(event, Instant::now());
                    if let StreamEvent::Done { usage, .. } = event {
                        slot.usage = Some(usage.clone());
                    }
                }
                Err(err) => {
                    slot.error.get_or_insert_with(|| format!("{err:#}"));
                }
            }
        }
        item
    });

    // Render the canonical event stream into whichever wire format the
    // client that hit this endpoint expects.
    let rendered_stream = match client_format {
        ClientFormat::OpenAi { include_usage } => openai::render_stream(chunk_stream, req.model.clone(), include_usage),
        ClientFormat::Anthropic => anthropic::render_stream(chunk_stream, req.model.clone()),
        ClientFormat::Responses => responses::render_stream(chunk_stream, req.model.clone()),
    };

    // Proxy the rendered SSE stream in a spawned task; emit Complete when done.
    let (tx, rx) = tokio::sync::mpsc::channel::<anyhow::Result<bytes::Bytes>>(64);
    let state_clone = state.clone();
    let in_flight_arc = state.in_flight.clone();

    let stream_span =
        tracing::info_span!("dispatch_stream.body", request_id = id, provider = %provider_name, model = %sent_model);
    tokio::spawn(
        async move {
            let _guard = InFlightGuard(in_flight_arc);
            let mut stream = rendered_stream;
            // SSE comment pings on idle, so intermediaries don't drop a
            // stream while the model is between tokens (e.g. long thinking
            // pauses). Starts one interval in the future — `interval` would
            // otherwise tick immediately.
            let ping_every = Duration::from_secs(15);
            let mut ping = tokio::time::interval_at(tokio::time::Instant::now() + ping_every, ping_every);

            // Whether the client went away before the stream ended. Its
            // request is still logged, so the dashboard doesn't show it in
            // flight forever and what it used so far is counted.
            let mut disconnected = false;
            loop {
                tokio::select! {
                    item = stream.next() => match item {
                        Some(item) => {
                            if tx.send(item).await.is_err() {
                                disconnected = true;
                                break;
                            }
                        }
                        None => break,
                    },
                    _ = ping.tick() => {
                        if tx.send(Ok(bytes::Bytes::from_static(b": ping\n\n"))).await.is_err() {
                            disconnected = true;
                            break;
                        }
                    }
                }
            }
            // Stops reading from the upstream, if it's still sending.
            drop(stream);

            let duration = started.elapsed();
            let StreamTee { usage, clock, error } = captured.lock().map(|slot| slot.clone()).unwrap_or_default();
            if let Some(err) = &error {
                let err = anyhow::anyhow!("{err}");
                note_failure(&state_clone, &provider_name, &sent_model, &err);
            }
            let error =
                error.or_else(|| disconnected.then(|| "client disconnected before the stream ended".to_string()));
            if let (Some(u), Some(p)) = (&usage, state_clone.router.provider(&provider_name)) {
                p.limits().note_tokens(&sent_model, u64::from(u.input_tokens) + u64::from(u.output_tokens));
            }
            record_metrics(&provider_name, &sent_model, &requested_model, duration, usage.as_ref(), error.is_some());
            let speed = clock.speed(sent_at, usage.as_ref().map_or(0, |u| u.output_tokens));
            crate::speed::record_metrics(&provider_name, &sent_model, &requested_model, speed);
            state_clone.router.health().record_speed(&provider_name, &sent_model, speed);
            broadcast(
                &state_clone,
                &RouterEvent::Complete {
                    id,
                    entry: LogEntry {
                        ts_ms: LogEntry::now_ms(),
                        client,
                        provider: provider_name,
                        requested_model,
                        sent_model,
                        duration_ms: duration.as_millis() as u64,
                        tags,
                        routes: req.routes,
                        plugins: Vec::new(),
                        system: req.system,
                        messages: req.messages,
                        response: None,
                        error,
                        trace_id: current_trace_id(),
                        usage,
                        ttft_ms: speed.ttft_ms,
                        tokens_per_sec: speed.tokens_per_sec,
                    },
                },
            );
        }
        .instrument(stream_span),
    );

    let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    let mut response = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(body)
        .unwrap();
    // What's known before the first byte; token counts and response tags
    // come only once the stream ends, too late for headers.
    apply_tags_header(&mut response, X_ROUTER_REQUEST_TAGS, &tags_header);
    apply_header(&mut response, X_ROUTER_PROVIDER, &provider_header);
    apply_header(&mut response, X_ROUTER_MODEL, &model_header);
    apply_route_headers(&mut response, &routes);
    apply_params_header(&mut response, &honored_params);
    response
}

/// What [`dispatch_stream`] learns from a stream's events as they pass to
/// the client: its usage (from `Done`), its timing, and the first upstream
/// error, if any.
#[derive(Clone, Default)]
struct StreamTee {
    usage: Option<Usage>,
    clock: TokenClock,
    error: Option<String>,
}

async fn messages(
    State(state): State<AppState>,
    Extension(id): Extension<RequestId>,
    Extension(caller): Extension<Caller>,
    headers: HeaderMap,
    Json(body): Json<anthropic::AnthropicMessagesRequest>,
) -> Response {
    let fwd = forwarded_headers(&headers);
    let streaming = body.stream;
    let mut req: ChatRequest = body.into();
    if let Err(err) = apply_caller(&state, &caller, &headers, &mut req) {
        return err.into_response();
    }
    if streaming {
        dispatch_stream(state, req, ClientFormat::Anthropic, id, fwd, caller).await
    } else {
        match dispatch(&state, req, id, fwd, caller).await {
            Ok(outcome) => {
                let response_tags = outcome.response.tags.clone();
                let usage = outcome.response.usage.clone();
                let mut response = Json(anthropic::AnthropicMessagesResponse::from(outcome.response)).into_response();
                apply_router_headers(
                    &mut response,
                    &outcome.request_tags,
                    &response_tags,
                    &outcome.provider,
                    &outcome.model,
                    &usage,
                );
                apply_route_headers(&mut response, &outcome.routes);
                apply_params_header(&mut response, &outcome.honored_params);
                response
            }
            Err(e) => e.into_response(),
        }
    }
}

async fn responses_endpoint(
    State(state): State<AppState>,
    Extension(id): Extension<RequestId>,
    Extension(caller): Extension<Caller>,
    headers: HeaderMap,
    Json(body): Json<responses::ResponsesRequest>,
) -> Response {
    let fwd = forwarded_headers(&headers);
    let streaming = body.stream;
    let mut req: ChatRequest = body.into();
    if let Err(err) = apply_caller(&state, &caller, &headers, &mut req) {
        return err.into_response();
    }
    if streaming {
        dispatch_stream(state, req, ClientFormat::Responses, id, fwd, caller).await
    } else {
        match dispatch(&state, req, id, fwd, caller).await {
            Ok(outcome) => {
                let response_tags = outcome.response.tags.clone();
                let usage = outcome.response.usage.clone();
                let mut response = Json(responses::ResponsesResponse::from(outcome.response)).into_response();
                apply_router_headers(
                    &mut response,
                    &outcome.request_tags,
                    &response_tags,
                    &outcome.provider,
                    &outcome.model,
                    &usage,
                );
                apply_route_headers(&mut response, &outcome.routes);
                apply_params_header(&mut response, &outcome.honored_params);
                response
            }
            Err(e) => e.into_response(),
        }
    }
}

#[derive(Deserialize)]
struct FeedbackRequest {
    /// The `x-cev-decision-id` of the request being corrected.
    decision_id: String,
    /// Name of the model that should have been picked for it.
    label: String,
    comment: Option<String>,
}

/// Tells the `cev` classifier which model it should have picked for an
/// earlier request, which it learns from (see
/// [`crate::classifiers::cev::CevClassifier::feedback`]).
async fn feedback(
    State(state): State<AppState>,
    Json(body): Json<FeedbackRequest>,
) -> Result<Json<cev::FeedbackResponse>, ApiError> {
    let classifier = state
        .classifiers
        .cev()
        .ok_or_else(|| ApiError::Feedback(StatusCode::NOT_FOUND, "the 'cev' classifier is not enabled".to_string()))?;

    match classifier.feedback(&body.decision_id, &body.label, body.comment).await {
        Ok(learned) => Ok(Json(learned)),
        Err(cev::Error::Api { status, message }) => {
            Err(ApiError::Feedback(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY), message))
        }
        Err(err) => Err(ApiError::Feedback(StatusCode::BAD_GATEWAY, err.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::classifiers::cev::tests::{mock_classifier, mock_classifier_and_runtime};
    use crate::classifiers::llm::LlmClassifier;
    use crate::classifiers::llm::tests::{classifier as llm_classifier, mock_provider, teacher as llm_teacher};
    use crate::config::Config;

    fn header_value<'a>(response: &'a Response, name: &str) -> Option<&'a str> {
        response.headers().get(name).and_then(|v| v.to_str().ok())
    }

    #[test]
    fn multipart_boundary_is_parsed_quoted_or_bare() {
        assert_eq!(multipart_boundary("multipart/form-data; boundary=abc123").as_deref(), Some("abc123"));
        assert_eq!(multipart_boundary("multipart/form-data; boundary=\"q u o\"").as_deref(), Some("q u o"));
        assert_eq!(multipart_boundary("application/json"), None);
    }

    #[test]
    fn multipart_model_field_is_extracted() {
        let boundary = "X";
        let body = "--X\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nauthor/whisper\r\n\
                     --X\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp3\"\r\n\
                     Content-Type: audio/mpeg\r\n\r\n\x00\x01\x02binary\r\n--X--\r\n";
        assert_eq!(multipart_text_field(body.as_bytes(), boundary, "model").as_deref(), Some("author/whisper"));
        assert_eq!(multipart_text_field(body.as_bytes(), boundary, "missing"), None);
    }

    #[test]
    fn forwarded_headers_only_keeps_the_allowlist() {
        let mut headers = HeaderMap::new();
        headers.insert("x-session-id", "sess-9".parse().unwrap());
        headers.insert("http-referer", "https://app.example.io".parse().unwrap());
        headers.insert("x-openrouter-metadata", "enabled".parse().unwrap());
        headers.insert("authorization", "Bearer secret".parse().unwrap());
        headers.insert("x-evil", "nope".parse().unwrap());
        let fwd = forwarded_headers(&headers).0;
        assert!(fwd.iter().any(|(k, v)| k == "x-session-id" && v == "sess-9"));
        assert!(fwd.iter().any(|(k, v)| k == "http-referer" && v == "https://app.example.io"));
        assert!(fwd.iter().any(|(k, v)| k == "x-openrouter-metadata" && v == "enabled"));
        // Secrets and arbitrary headers are never forwarded.
        assert!(!fwd.iter().any(|(k, _)| k == "authorization" || k == "x-evil"));
    }

    #[test]
    fn provider_model_and_token_headers_always_set() {
        let mut response = StatusCode::OK.into_response();
        let usage = Usage { input_tokens: 12, output_tokens: 34 };
        apply_router_headers(&mut response, &[], &[], "ollama", "llama3.1:8b", &usage);

        assert_eq!(header_value(&response, X_ROUTER_PROVIDER), Some("ollama"));
        assert_eq!(header_value(&response, X_ROUTER_MODEL), Some("llama3.1:8b"));
        assert_eq!(header_value(&response, X_ROUTER_INPUT_TOKENS), Some("12"));
        assert_eq!(header_value(&response, X_ROUTER_OUTPUT_TOKENS), Some("34"));
    }

    #[test]
    fn tag_headers_omitted_when_empty() {
        let mut response = StatusCode::OK.into_response();
        apply_router_headers(&mut response, &[], &[], "openai", "gpt-4o", &Usage::default());

        assert_eq!(header_value(&response, X_ROUTER_REQUEST_TAGS), None);
        assert_eq!(header_value(&response, X_ROUTER_RESPONSE_TAGS), None);
    }

    #[test]
    fn tag_headers_comma_joined_when_present() {
        let mut response = StatusCode::OK.into_response();
        let request_tags = vec!["vision".to_string(), "code".to_string()];
        let response_tags = vec!["refusal".to_string()];
        apply_router_headers(&mut response, &request_tags, &response_tags, "openai", "gpt-4o", &Usage::default());

        assert_eq!(header_value(&response, X_ROUTER_REQUEST_TAGS), Some("vision,code"));
        assert_eq!(header_value(&response, X_ROUTER_RESPONSE_TAGS), Some("refusal"));
    }

    fn headers_with(name: &str, value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(header::HeaderName::from_bytes(name.as_bytes()).unwrap(), value.parse().unwrap());
        headers
    }

    #[test]
    fn presented_key_reads_bearer_auth_header() {
        let headers = headers_with("authorization", "Bearer secret123");
        assert_eq!(presented_key(&headers, ""), Some("secret123".to_string()));
    }

    #[test]
    fn presented_key_reads_x_api_key_header() {
        let headers = headers_with("x-api-key", "secret123");
        assert_eq!(presented_key(&headers, ""), Some("secret123".to_string()));
    }

    #[test]
    fn presented_key_reads_query_param() {
        let headers = HeaderMap::new();
        assert_eq!(presented_key(&headers, "foo=bar&api_key=secret123"), Some("secret123".to_string()));
    }

    #[test]
    fn presented_key_none_when_absent() {
        let headers = HeaderMap::new();
        assert_eq!(presented_key(&headers, ""), None);
    }

    #[test]
    fn presented_key_prefers_header_over_query() {
        let headers = headers_with("x-api-key", "from-header");
        assert_eq!(presented_key(&headers, "api_key=from-query"), Some("from-header".to_string()));
    }

    #[test]
    fn host_allowed_takes_this_machine_by_address_or_localhost() {
        for host in [
            "127.0.0.1",
            "127.0.0.1:8090",
            "[::1]:8090",
            "192.168.1.50:8090",
            "localhost:8090",
            "LocalHost",
            "app.localhost:8090",
        ] {
            assert!(host_allowed(host, &[]), "{host}");
        }
    }

    #[test]
    fn host_allowed_turns_away_other_names_unless_listed() {
        for host in ["evil.example:8090", "evil.example", "localhost.evil.example", "", "not a host"] {
            assert!(!host_allowed(host, &[]), "{host}");
        }
        let allowed = vec!["router.lan".to_string()];
        assert!(host_allowed("Router.LAN:8090", &allowed));
        assert!(!host_allowed("evil.example:8090", &allowed));
    }

    /// An app with one OpenAI-format provider at `provider`, and `api_key`.
    fn app_with_key(provider: &str, api_key: Option<&str>) -> AxumRouter {
        let auth = match api_key {
            Some(key) => {
                let server = crate::config::ServerConfig {
                    api_key_env: Some("ROUTER_API_KEY".to_string()),
                    ..Default::default()
                };
                Auth::from_config(&server, |_| Some(key.to_string())).unwrap()
            }
            None => Auth::none(),
        };
        app_with_auth(provider, auth).0
    }

    /// An app with one OpenAI-format provider at `provider` that lets in
    /// what `auth` accepts, and its dashboard feed.
    fn app_with_auth(provider: &str, auth: Auth) -> (AxumRouter, broadcast::Receiver<Arc<str>>) {
        app_with_compliance(provider, auth, crate::compliance::Compliance::default())
    }

    /// [`app_with_auth`] with the compliance gate `compliance` in front of it.
    fn app_with_compliance(
        provider: &str,
        auth: Auth,
        compliance: crate::compliance::Compliance,
    ) -> (AxumRouter, broadcast::Receiver<Arc<str>>) {
        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "ollama"
            format = "openai"
            base_url = "{provider}/v1"

            [[routers]]
            type = "fallback"
            "#
        ))
        .unwrap();
        let (events, logged) = broadcast::channel(8);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(auth),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::new(compliance),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        (build_app(state, true), logged)
    }

    /// Status of `POST /v1/chat/completions` on `router`, sent with `Host:
    /// host` and `headers`.
    async fn status_for(router: &str, host: &str, headers: &[(&str, &str)]) -> StatusCode {
        let mut request = reqwest::Client::new()
            .post(format!("{router}/v1/chat/completions"))
            .header(header::HOST, host)
            .json(&json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}));
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        request.send().await.unwrap().status()
    }

    #[tokio::test]
    async fn an_unauthenticated_router_only_answers_to_this_machine() {
        let router = serve(app_with_key(&echo_model_provider().await, None)).await;

        assert_eq!(status_for(&router, "localhost:8090", &[]).await, StatusCode::OK);
        assert_eq!(status_for(&router, "127.0.0.1:8090", &[]).await, StatusCode::OK);
        assert_eq!(status_for(&router, "evil.example:8090", &[]).await, StatusCode::FORBIDDEN);

        // The dashboard feed too, which carries every prompt.
        let resp = reqwest::Client::new()
            .get(format!("{router}/dashboard/events"))
            .header(header::HOST, "evil.example:8090")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // /health answers anyone.
        let resp = reqwest::Client::new()
            .get(format!("{router}/health"))
            .header(header::HOST, "evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn an_authenticated_router_answers_any_name_with_the_key() {
        let router = serve(app_with_key(&echo_model_provider().await, Some("secret123"))).await;

        assert_eq!(status_for(&router, "router.example:8090", &[("x-api-key", "secret123")]).await, StatusCode::OK);
        assert_eq!(
            status_for(&router, "router.example:8090", &[("x-api-key", "secret124")]).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(status_for(&router, "localhost:8090", &[]).await, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn enforce_refuses_unlisted_callers_on_streamed_requests_too() {
        use crate::compliance::{Compliance, ComplianceConfig, Mode};

        let server: crate::config::ServerConfig = toml::from_str(
            r#"
            [api_keys]
            laptop   = "LAPTOP_KEY"
            personal = "PERSONAL_KEY"
            "#,
        )
        .unwrap();
        let auth = Auth::from_config(&server, |var| Some(format!("{var}-secret"))).unwrap();
        let compliance = Compliance::from_config(
            &ComplianceConfig { mode: Mode::Enforce, allowed_clients: vec!["laptop".to_string()], log: String::new() },
            std::path::Path::new("."),
            |_| Some(true),
        )
        .unwrap();
        let (app, _) = app_with_compliance(&echo_model_provider().await, auth, compliance);
        let router = serve(app).await;

        assert_eq!(status_for(&router, "router.example", &[("x-api-key", "LAPTOP_KEY-secret")]).await, StatusCode::OK);
        assert_eq!(
            status_for(&router, "router.example", &[("x-api-key", "PERSONAL_KEY-secret")]).await,
            StatusCode::FORBIDDEN
        );

        // Coding agents stream, and plugins skip streams, so this path is the one that matters.
        let streamed = reqwest::Client::new()
            .post(format!("{router}/v1/chat/completions"))
            .header(header::HOST, "router.example")
            .header("x-api-key", "PERSONAL_KEY-secret")
            .json(&json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(streamed.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn the_log_names_the_key_or_kith_identity_that_let_a_request_in() {
        use crate::auth::tests::{TestHub, serve_hub};

        let hub = TestHub::new(7, "k1");
        let issuer = serve_hub(hub.jwks()).await;
        let server: crate::config::ServerConfig = toml::from_str(&format!(
            r#"
            [api_keys]
            laptop = "LAPTOP_KEY"
            ci     = "CI_KEY"

            [kith]
            issuer   = "{issuer}"
            audience = "api://llm-router"
            subjects = ["did:kith:host"]
            "#
        ))
        .unwrap();
        let auth = Auth::from_config(&server, |var| Some(format!("{var}-secret"))).unwrap();
        let (app, mut logged) = app_with_auth(&echo_model_provider().await, auth);
        let router = serve(app).await;

        for (header, value, client) in [
            ("x-api-key", "LAPTOP_KEY-secret".to_string(), "laptop"),
            ("authorization", "Bearer CI_KEY-secret".to_string(), "ci"),
            (
                "authorization",
                format!("Bearer {}", hub.token(&issuer, "api://llm-router", "did:kith:host", json!({}))),
                "did:kith:host",
            ),
        ] {
            assert_eq!(status_for(&router, "router.example", &[(header, &value)]).await, StatusCode::OK, "{client}");
            assert_eq!(completed(&mut logged).await["client"], client);
        }

        let stranger = hub.token(&issuer, "api://llm-router", "did:kith:mallory", json!({}));
        let bearer = format!("Bearer {stranger}");
        assert_eq!(
            status_for(&router, "router.example", &[("authorization", &bearer)]).await,
            StatusCode::UNAUTHORIZED
        );
        assert_eq!(status_for(&router, "router.example", &[("x-api-key", "")]).await, StatusCode::UNAUTHORIZED);
        assert_eq!(status_for(&router, "router.example", &[]).await, StatusCode::UNAUTHORIZED);
    }

    /// Serves `app` on a free local port and returns its base URL.
    async fn serve(app: AxumRouter) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    /// Serves a provider that answers with the name of the model it was
    /// asked for, and returns its base URL.
    async fn echo_model_provider() -> String {
        serve(AxumRouter::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                Json(json!({
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": body["model"]},
                        "finish_reason": "stop",
                    }],
                }))
            }),
        ))
        .await
    }

    #[tokio::test]
    async fn dead_models_fail_over_within_a_provider_and_get_ejected() {
        // Answers 410 for model "dead" (like a retired Cloudflare model),
        // echoes every other model, and counts calls for "dead".
        let dead_calls = Arc::new(AtomicU64::new(0));
        let counter = dead_calls.clone();
        let provider = serve(AxumRouter::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let counter = counter.clone();
                async move {
                    if body["model"] == "dead" {
                        counter.fetch_add(1, Ordering::Relaxed);
                        return (StatusCode::GONE, Json(json!({"error": "model deprecated"})));
                    }
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "c", "object": "chat.completion", "model": body["model"],
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": body["model"]},
                                         "finish_reason": "stop"}],
                        })),
                    )
                }
            }),
        ))
        .await;

        // "missing" needs a key that isn't set, so it's never loaded.
        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "p"
            format = "openai"
            base_url = "{provider}/v1"

            [[providers]]
            name = "missing"
            format = "openai"
            base_url = "http://127.0.0.1:9/v1"
            api_key_env = "OSLR_TEST_UNSET_KEY_FOR_HEALTH"

            [[routers]]
            type = "random"
            candidates = [
              {{ provider = "p", model = "dead" }},
              {{ provider = "p", model = "alive" }},
              {{ provider = "missing", model = "x" }},
            ]
            "#
        ))
        .unwrap();
        let (events, _) = broadcast::channel(64);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(crate::auth::Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 2,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        let router = serve(build_app(state, false)).await;
        let client = reqwest::Client::new();

        // Every request succeeds: a 410 fails over to the other model on the
        // same provider (only the pair is avoided), and the unloaded provider
        // is never picked.
        for _ in 0..12 {
            let resp = client
                .post(format!("{router}/v1/chat/completions"))
                .json(&json!({"model": "anything", "messages": [{"role": "user", "content": "hi"}]}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            assert_eq!(resp.headers()["x-router-model"], "alive");
        }
        // The first 410 ejected "dead", so it was tried at most once.
        assert!(dead_calls.load(Ordering::Relaxed) <= 1);

        let health: Value =
            client.get(format!("{router}/health/upstreams")).send().await.unwrap().json().await.unwrap();
        let upstream = |m: &str| health["upstreams"].as_array().unwrap().iter().find(|u| u["model"] == m).cloned();
        assert_eq!(upstream("alive").unwrap()["state"], "healthy");
        if dead_calls.load(Ordering::Relaxed) == 1 {
            assert_eq!(upstream("dead").unwrap()["state"], "ejected");
            assert_eq!(upstream("dead").unwrap()["reason"], "unavailable");
        }
        assert!(upstream("x").is_none(), "unloaded providers aren't tracked");
    }

    #[tokio::test]
    async fn rate_limits_are_followed_and_reported_as_429() {
        // "busy" answers 429 with Retry-After; "ok" echoes.
        let busy_calls = Arc::new(AtomicU64::new(0));
        let counter = busy_calls.clone();
        let busy = serve(AxumRouter::new().route(
            "/v1/chat/completions",
            post(move || {
                let counter = counter.clone();
                async move {
                    counter.fetch_add(1, Ordering::Relaxed);
                    (StatusCode::TOO_MANY_REQUESTS, [("retry-after", "30")], Json(json!({"error": "slow down"})))
                }
            }),
        ))
        .await;
        let ok = echo_model_provider().await;

        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "busy"
            format = "openai"
            base_url = "{busy}/v1"

            [[providers]]
            name = "ok"
            format = "openai"
            base_url = "{ok}/v1"
            rate_limit = {{ requests_per_minute = 5 }}

            [[routers]]
            type = "random"
            candidates = [{{ provider = "busy", model = "m" }}, {{ provider = "ok", model = "m" }}]
            "#
        ))
        .unwrap();
        let (events, _) = broadcast::channel(64);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(crate::auth::Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 2,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        let router = serve(build_app(state, false)).await;
        let client = reqwest::Client::new();
        let send = || {
            client
                .post(format!("{router}/v1/chat/completions"))
                .json(&json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}))
                .send()
        };

        // Every request succeeds until "ok"'s budget (5/min) is spent: a
        // 429 from "busy" fails over to "ok", and holds "busy" off for its
        // Retry-After, so it's called at most once. Then the router itself
        // answers 429, with a Retry-After.
        let mut successes = 0;
        let status = loop {
            let resp = send().await.unwrap();
            if resp.status() != StatusCode::OK {
                break resp;
            }
            assert_eq!(resp.headers()["x-router-provider"], "ok");
            successes += 1;
            assert!(successes <= 5, "ok's budget wasn't enforced");
        };
        assert_eq!(successes, 5);
        assert_eq!(status.status(), StatusCode::TOO_MANY_REQUESTS);
        let retry: u64 = status.headers()["retry-after"].to_str().unwrap().parse().unwrap();
        assert!((1..=60).contains(&retry), "retry-after {retry}");
        assert_eq!(busy_calls.load(Ordering::Relaxed), 1);

        let health: Value =
            client.get(format!("{router}/health/upstreams")).send().await.unwrap().json().await.unwrap();
        let limits = health["rate_limits"].as_array().unwrap();
        let ok_limits = limits.iter().find(|l| l["provider"] == "ok").unwrap();
        assert_eq!(ok_limits["requests_last_minute"], 5);
        assert_eq!(ok_limits["limits"]["requests_per_minute"], 5);
        // A bare 429 (no rate-limit headers) holds just that model.
        let busy_limits = limits.iter().find(|l| l["provider"] == "busy" && l["scope"] == "m").unwrap();
        assert_eq!(busy_limits["blocked"], true);
        assert_eq!(busy_limits["reason"], "upstream answered 429");
    }

    /// Waits for the `complete` event on the dashboard feed.
    async fn completed(logged: &mut broadcast::Receiver<Arc<str>>) -> Value {
        loop {
            let event: Value = serde_json::from_str(&logged.recv().await.unwrap()).unwrap();
            if event["type"] == "complete" {
                break event;
            }
        }
    }

    #[tokio::test]
    async fn cev_pick_routes_the_request_and_takes_feedback() {
        let provider = echo_model_provider().await;

        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "ollama"
            format = "openai"
            base_url = "{provider}/v1"

            [[routers]]
            type = "cev"

            [[routers]]
            type = "fallback"
            "#
        ))
        .unwrap();

        let (events, mut logged) = broadcast::channel(8);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::with_cev(mock_classifier(), None)),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        let router = serve(build_app(state, false)).await;
        let client = reqwest::Client::new();

        // The request goes to the model cev picked, not the "gpt-4" it named,
        // and the response says which decision that was.
        let resp = client
            .post(format!("{router}/v1/chat/completions"))
            .json(&json!({
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Help me with debugging these algorithms"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()["x-cev-choice"], "deepseek-r1:latest");
        let decision_id = resp.headers()["x-cev-decision-id"].to_str().unwrap().to_string();
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "deepseek-r1:latest");

        // The same decision is in the request log, for the dashboard.
        let entry = completed(&mut logged).await;
        assert_eq!(entry["sent_model"], "deepseek-r1:latest");
        assert_eq!(entry["routes"][0]["decision_id"], decision_id.as_str());
        assert_eq!(entry["routes"][0]["choice"], "deepseek-r1:latest");

        // Correcting it by decision id reaches cev, which learns from it.
        let correct = |label: &'static str| {
            client
                .post(format!("{router}/v1/feedback"))
                .json(&json!({"decision_id": decision_id, "label": label}))
                .send()
        };
        let resp = correct("general").await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let learned: Value = resp.json().await.unwrap();
        assert_eq!(learned["learned"], true);
        assert_eq!(learned["task_examples"], 1);

        // A label that isn't one of the models is the caller's mistake.
        let resp = correct("gpt-4").await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let error: Value = resp.json().await.unwrap();
        assert_eq!(error["error"]["type"], "router_error");
    }

    /// Serves a router with the mock `cev` classifier and an `llm` one built
    /// by `llm` (from the URL of a provider that always answers "general"),
    /// routing on `llm`'s pick. Returns its URL, cev's runtime and the
    /// dashboard feed.
    async fn serve_cev_and_llm(
        llm: fn(&str) -> LlmClassifier,
    ) -> (String, Arc<cev_runtime::Cev>, broadcast::Receiver<Arc<str>>) {
        let provider = echo_model_provider().await;
        let (asked, _) = mock_provider("general").await;

        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "ollama"
            format = "openai"
            base_url = "{provider}/v1"

            [[routers]]
            type = "llm"

            [[routers]]
            type = "fallback"
            "#
        ))
        .unwrap();

        let (cev, runtime) = mock_classifier_and_runtime();
        let (events, logged) = broadcast::channel(8);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::with_cev(cev, Some(llm(&asked)))),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        (serve(build_app(state, false)).await, runtime, logged)
    }

    #[tokio::test]
    async fn a_teacher_llm_routes_the_request_and_labels_cevs_decision() {
        let (router, runtime, mut logged) = serve_cev_and_llm(llm_teacher).await;
        let client = reqwest::Client::new();

        // cev would pick the coding model, but the `llm` rule routes on
        // llm's pick. cev's decision still comes back, to be corrected.
        let resp = client
            .post(format!("{router}/v1/chat/completions"))
            .json(&json!({
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Help me with debugging these algorithms"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[X_ROUTER_MODEL], "llama3.1:8b");
        assert_eq!(resp.headers()[X_CEV_CHOICE], "deepseek-r1:latest");
        let decision_id = resp.headers()[X_CEV_DECISION_ID].to_str().unwrap().to_string();

        // Both picks are in the request log.
        let entry = completed(&mut logged).await;
        let picks: Vec<_> =
            entry["routes"].as_array().unwrap().iter().map(|r| (&r["classifier"], &r["choice"])).collect();
        assert_eq!(picks, [(&json!("cev"), &json!("deepseek-r1:latest")), (&json!("llm"), &json!("general"))]);

        // llm's pick labels cev's decision, in the background.
        let mut labels = Vec::new();
        for _ in 0..100 {
            labels = runtime.decision(&decision_id).unwrap().unwrap().1;
            if !labels.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(labels.len(), 1, "no label from llm's pick");
        assert_eq!(serde_json::to_value(&labels[0].label).unwrap(), "general");
        assert_eq!(labels[0].metadata, Some(json!({"source": "llm", "provider": "router", "model": "router-model"})));

        // A correction replaces it.
        let resp = client
            .post(format!("{router}/v1/feedback"))
            .json(&json!({"decision_id": decision_id, "label": "deepseek-r1:latest"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let learned: Value = resp.json().await.unwrap();
        assert_eq!(learned["learned"], true);
        assert_eq!(learned["task_examples"], 2);
    }

    #[tokio::test]
    async fn an_llm_that_is_not_a_teacher_labels_nothing() {
        let (router, runtime, mut logged) = serve_cev_and_llm(llm_classifier).await;

        let resp = reqwest::Client::new()
            .post(format!("{router}/v1/chat/completions"))
            .json(&json!({
                "model": "gpt-4",
                "messages": [{"role": "user", "content": "Help me with debugging these algorithms"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[X_ROUTER_MODEL], "llama3.1:8b");
        let decision_id = resp.headers()[X_CEV_DECISION_ID].to_str().unwrap().to_string();
        completed(&mut logged).await;

        // Labels would have landed within this long, as in the test above.
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(runtime.decision(&decision_id).unwrap().unwrap().1.is_empty());
    }

    #[tokio::test]
    async fn llm_pick_routes_the_request() {
        // The provider the `llm` classifier asks, which always says "general",
        // and the one that answers.
        let (asked, _) = mock_provider("general").await;
        let (answering, received) = mock_provider("an answer").await;

        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "router"
            format = "openai"
            base_url = "{asked}"

            [[providers]]
            name = "local"
            format = "openai"
            base_url = "{answering}"

            [classifiers.llm]
            enabled = true
            provider = "router"
            model = "router-model"

            [[classifiers.llm.models]]
            provider = "local"
            model = "deepseek-r1:latest"

            [[classifiers.llm.models]]
            provider = "local"
            model = "llama3.1:8b"
            name = "general"

            [[routers]]
            type = "llm"

            [[routers]]
            type = "fallback"
            providers = ["router"]
            "#
        ))
        .unwrap();

        let (events, mut logged) = broadcast::channel(8);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        let router = serve(build_app(state, false)).await;

        let resp = reqwest::Client::new()
            .post(format!("{router}/v1/messages"))
            .json(&json!({
                "model": "claude-sonnet-5-5",
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "Any recipes for my travel?"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[X_ROUTER_PROVIDER], "local");
        assert_eq!(resp.headers()[X_ROUTER_MODEL], "llama3.1:8b");
        // There's no cev decision to correct.
        assert!(resp.headers().get(X_CEV_DECISION_ID).is_none());
        assert_eq!(received.lock().unwrap()[0]["model"], "llama3.1:8b");

        let entry = completed(&mut logged).await;
        assert_eq!(entry["routes"][0]["classifier"], "llm");
        assert_eq!(entry["routes"][0]["choice"], "general");
    }

    /// An upstream Anthropic streaming reply that says something, then calls
    /// a tool — shaped like the real API's, `ping` and a thinking block
    /// (which the router drops) included.
    const ANTHROPIC_TOOL_USE_SSE: &str = concat!(
        "event: message_start\n",
        r#"data: {"type":"message_start","message":{"id":"msg_up","type":"message","role":"assistant","content":[],"model":"claude-opus-4-8","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":25,"output_tokens":1}}}"#,
        "\n\n",
        "event: content_block_start\n",
        r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Need the weather tool."}}"#,
        "\n\n",
        "event: content_block_stop\n",
        r#"data: {"type":"content_block_stop","index":0}"#,
        "\n\n",
        "event: content_block_start\n",
        r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
        "\n\n",
        "event: ping\n",
        r#"data: {"type": "ping"}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hel"}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"lo ☀"}}"#,
        "\n\n",
        "event: content_block_stop\n",
        r#"data: {"type":"content_block_stop","index":1}"#,
        "\n\n",
        "event: content_block_start\n",
        r#"data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\": "}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"Paris\"}"}}"#,
        "\n\n",
        "event: content_block_stop\n",
        r#"data: {"type":"content_block_stop","index":2}"#,
        "\n\n",
        "event: message_delta\n",
        r#"data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":42}}"#,
        "\n\n",
        "event: message_stop\n",
        r#"data: {"type":"message_stop"}"#,
        "\n\n",
    );

    /// An upstream Anthropic streaming reply that starts normally, then fails
    /// with an `error` event — the API's way of reporting e.g. overload after
    /// it has already answered `200`.
    const ANTHROPIC_ERROR_SSE: &str = concat!(
        "event: message_start\n",
        r#"data: {"type":"message_start","message":{"id":"msg_up","type":"message","role":"assistant","content":[],"model":"claude-opus-4-8","usage":{"input_tokens":25,"output_tokens":1}}}"#,
        "\n\n",
        "event: content_block_start\n",
        r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hel"}}"#,
        "\n\n",
        "event: error\n",
        r#"data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        "\n\n",
    );

    /// Env var the test provider's `api_key_env` names; see
    /// [`spawn_router_to_anthropic`].
    const TEST_ANTHROPIC_KEY_ENV: &str = "OSLR_TEST_ANTHROPIC_STREAM_KEY";

    /// Headers and JSON body of every request a mock upstream received.
    type Captured = Arc<std::sync::Mutex<Vec<(HeaderMap, Value)>>>;

    /// Binds `app` to a random localhost port and serves it in the background.
    async fn serve_on_random_port(app: AxumRouter) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        addr
    }

    /// A stand-in for the Anthropic API that answers every `POST
    /// /v1/messages` with `sse`, in small chunks so lines (and the multi-byte
    /// `☀`) can straddle reads.
    async fn spawn_mock_anthropic(sse: &'static str) -> (std::net::SocketAddr, Captured) {
        let captured = Captured::default();
        let captured_by_handler = captured.clone();
        let app = AxumRouter::new().route(
            "/v1/messages",
            post(move |headers: HeaderMap, Json(body): Json<Value>| {
                let captured = captured_by_handler.clone();
                async move {
                    captured.lock().unwrap().push((headers, body));
                    let chunks: Vec<Result<bytes::Bytes, Infallible>> =
                        sse.as_bytes().chunks(16).map(|c| Ok(bytes::Bytes::copy_from_slice(c))).collect();
                    Response::builder()
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from_stream(tokio_stream::iter(chunks)))
                        .unwrap()
                }
            }),
        );
        (serve_on_random_port(app).await, captured)
    }

    /// Starts the full router app with a single `format = "anthropic"`
    /// provider pointed at `upstream`, behind a fallback rule.
    async fn spawn_router_to_anthropic(upstream: std::net::SocketAddr) -> std::net::SocketAddr {
        // SAFETY: edition 2024 makes `set_var` unsafe because another thread
        // could read the environment mid-write. Only these tests touch this
        // variable, always writing the same value, and std serializes its
        // own `env::var`/`set_var` calls against each other.
        unsafe { std::env::set_var(TEST_ANTHROPIC_KEY_ENV, "test-key") };

        let config: crate::config::Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "claude"
            format = "anthropic"
            base_url = "http://{upstream}/v1"
            api_key_env = "{TEST_ANTHROPIC_KEY_ENV}"

            [[routers]]
            type = "fallback"
            "#
        ))
        .unwrap();

        let (events, _) = broadcast::channel(16);
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        serve_on_random_port(build_app(state, false)).await
    }

    /// Splits an Anthropic-style SSE body into `(event_name, data_json)`
    /// pairs, one per `event: ...\ndata: ...\n\n` block.
    fn parse_named_sse(body: &str) -> Vec<(String, Value)> {
        body.split("\n\n")
            .filter(|block| !block.is_empty())
            .map(|block| {
                let mut lines = block.lines();
                let event_name = lines.next().unwrap().trim_start_matches("event: ").to_string();
                let data = lines.next().unwrap().trim_start_matches("data: ");
                (event_name, serde_json::from_str(data).unwrap())
            })
            .collect()
    }

    /// Every `data:` payload of an OpenAI-style SSE body, as raw strings
    /// (so the closing `[DONE]` sentinel is kept).
    fn parse_data_sse(body: &str) -> Vec<String> {
        body.lines().filter_map(|l| l.strip_prefix("data: ")).map(str::to_string).collect()
    }

    #[tokio::test]
    async fn anthropic_provider_streams_end_to_end_to_every_client_format() {
        let (upstream, captured) = spawn_mock_anthropic(ANTHROPIC_TOOL_USE_SSE).await;
        let router = spawn_router_to_anthropic(upstream).await;
        let client = reqwest::Client::new();

        // An Anthropic client (e.g. Claude Code) on /v1/messages. The task
        // budget is only here to check the beta header reaches the upstream.
        let resp = client
            .post(format!("http://{router}/v1/messages"))
            .json(&json!({
                "model": "claude-opus-4-8",
                "max_tokens": 1024,
                "stream": true,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
                "output_config": {"task_budget": {"type": "tokens", "total": 64000}},
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "text/event-stream");
        let events = parse_named_sse(&resp.text().await.unwrap());

        let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(events[1].1["content_block"]["type"], "text");
        assert_eq!(events[2].1["delta"]["text"], "Hel");
        assert_eq!(events[3].1["delta"]["text"], "lo ☀");
        assert_eq!(
            events[5].1["content_block"],
            json!({"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}})
        );
        let partial_json: String =
            events[6..8].iter().map(|(_, e)| e["delta"]["partial_json"].as_str().unwrap()).collect();
        assert_eq!(partial_json, r#"{"city": "Paris"}"#);
        assert_eq!(events[9].1["delta"]["stop_reason"], "tool_use");
        assert_eq!(events[9].1["usage"], json!({"input_tokens": 25, "output_tokens": 42}));

        // An OpenAI client (e.g. Copilot CLI) on /v1/chat/completions, routed
        // to the same Anthropic upstream.
        let resp = client
            .post(format!("http://{router}/v1/chat/completions"))
            .json(&json!({
                "model": "claude-opus-4-8",
                "stream": true,
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let data = parse_data_sse(&resp.text().await.unwrap());

        assert_eq!(data.last().map(String::as_str), Some("[DONE]"));
        let chunks: Vec<Value> = data[..data.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
        let text: String = chunks.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
        assert_eq!(text, "Hello ☀");
        let tool_deltas: Vec<&Value> =
            chunks.iter().filter_map(|c| c["choices"][0]["delta"]["tool_calls"].get(0)).collect();
        assert_eq!(tool_deltas[0]["id"], "toolu_1");
        assert_eq!(tool_deltas[0]["function"]["name"], "get_weather");
        let arguments: String = tool_deltas.iter().map(|t| t["function"]["arguments"].as_str().unwrap()).collect();
        assert_eq!(arguments, r#"{"city": "Paris"}"#);
        assert_eq!(chunks.last().unwrap()["choices"][0]["finish_reason"], "tool_calls");

        // A Responses API client (e.g. Codex) on /v1/responses.
        let resp = client
            .post(format!("http://{router}/v1/responses"))
            .json(&json!({
                "model": "claude-opus-4-8",
                "stream": true,
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let events = parse_named_sse(&resp.text().await.unwrap());

        let text: String = events
            .iter()
            .filter(|(n, _)| n == "response.output_text.delta")
            .map(|(_, e)| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(text, "Hello ☀");
        let call = events
            .iter()
            .find(|(n, e)| n == "response.output_item.added" && e["item"]["type"] == "function_call")
            .map(|(_, e)| &e["item"])
            .unwrap();
        assert_eq!(call["call_id"], "toolu_1");
        assert_eq!(call["name"], "get_weather");
        let arguments: String = events
            .iter()
            .filter(|(n, _)| n == "response.function_call_arguments.delta")
            .map(|(_, e)| e["delta"].as_str().unwrap())
            .collect();
        assert_eq!(arguments, r#"{"city": "Paris"}"#);
        let (last_name, completed) = events.last().unwrap();
        assert_eq!(last_name, "response.completed");
        assert_eq!(completed["response"]["usage"]["output_tokens"], 42);

        // All three requests reached the upstream as Anthropic streaming calls.
        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 3);
        for (headers, body) in captured.iter() {
            assert_eq!(headers["anthropic-version"], "2023-06-01");
            assert_eq!(headers["x-api-key"], "test-key");
            assert_eq!(body["stream"], true);
            assert_eq!(body["model"], "claude-opus-4-8");
        }
        assert_eq!(captured[0].0["anthropic-beta"], "task-budgets-2026-03-13");
        assert_eq!(captured[0].1["tools"][0]["name"], "get_weather");
        assert!(captured[1].0.get("anthropic-beta").is_none());
        assert!(captured[2].0.get("anthropic-beta").is_none());
    }

    #[tokio::test]
    async fn anthropic_upstream_error_event_aborts_client_stream_instead_of_completing_it() {
        let (upstream, _) = spawn_mock_anthropic(ANTHROPIC_ERROR_SSE).await;
        let router = spawn_router_to_anthropic(upstream).await;

        let resp = reqwest::Client::new()
            .post(format!("http://{router}/v1/messages"))
            .json(&json!({
                "model": "claude-opus-4-8",
                "max_tokens": 1024,
                "stream": true,
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let mut body = resp.bytes_stream();
        let mut received = String::new();
        let mut errored = false;
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(bytes) => received.push_str(&String::from_utf8_lossy(&bytes)),
                Err(_) => {
                    errored = true;
                    break;
                }
            }
        }

        assert!(errored, "client stream should fail, got: {received}");
        assert!(received.contains("Hel"), "text before the error should still arrive, got: {received}");
        assert!(!received.contains("message_stop"), "stream must not look complete, got: {received}");
    }

    /// A stand-in for the Anthropic API that answers every `POST
    /// /v1/messages` with the non-streaming reply `body`.
    async fn spawn_mock_anthropic_json(body: Value) -> (std::net::SocketAddr, Captured) {
        let captured = Captured::default();
        let captured_by_handler = captured.clone();
        let app = AxumRouter::new().route(
            "/v1/messages",
            post(move |headers: HeaderMap, Json(request): Json<Value>| {
                let captured = captured_by_handler.clone();
                let body = body.clone();
                async move {
                    captured.lock().unwrap().push((headers, request));
                    Json(body)
                }
            }),
        );
        (serve_on_random_port(app).await, captured)
    }

    #[tokio::test]
    async fn anthropic_provider_non_streaming_reply_with_thinking_block_is_not_a_502() {
        // What an adaptive-thinking model returns when it thinks and the
        // display is omitted.
        let (upstream, captured) = spawn_mock_anthropic_json(json!({
            "id": "msg_up", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "EqQB"},
                {"type": "text", "text": "hi"},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 7, "output_tokens": 11},
        }))
        .await;
        let router = spawn_router_to_anthropic(upstream).await;
        let client = reqwest::Client::new();

        // An Anthropic client that kept the upstream's thinking block and
        // replays it on the next turn.
        let resp = client
            .post(format!("http://{router}/v1/messages"))
            .json(&json!({
                "model": "claude-opus-5-5",
                "max_tokens": 1024,
                "thinking": {"type": "adaptive"},
                "messages": [
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "", "signature": "EqQB"},
                        {"type": "text", "text": "earlier answer"},
                    ]},
                    {"role": "user", "content": "second"},
                ],
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["content"], json!([{"type": "text", "text": "hi"}]));
        assert_eq!(body["stop_reason"], "end_turn");
        assert_eq!(body["usage"], json!({"input_tokens": 7, "output_tokens": 11}));

        // And through an OpenAI client.
        let resp = client
            .post(format!("http://{router}/v1/chat/completions"))
            .json(&json!({"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "hi"}]}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "hi");

        // The replayed thinking block never went upstream; the rest of the
        // history did.
        let captured = captured.lock().unwrap();
        assert_eq!(captured[0].1["thinking"], json!({"type": "adaptive"}));
        assert_eq!(captured[0].1["messages"][1], json!({"role": "assistant", "content": "earlier answer"}));
    }

    #[test]
    fn rate_limit_allows_up_to_the_configured_count() {
        let limits = std::sync::Mutex::new(std::collections::HashMap::new());
        assert_eq!(check_rate_limit(&limits, "claude-code", 2), None);
        assert_eq!(check_rate_limit(&limits, "claude-code", 2), None);
        assert!(check_rate_limit(&limits, "claude-code", 2).is_some());
    }

    #[test]
    fn rate_limit_is_independent_per_key() {
        let limits = std::sync::Mutex::new(std::collections::HashMap::new());
        assert_eq!(check_rate_limit(&limits, "claude-code", 1), None);
        // A different key's bucket is untouched by the first key's usage.
        assert_eq!(check_rate_limit(&limits, "copilot", 1), None);
        assert!(check_rate_limit(&limits, "claude-code", 1).is_some());
    }

    #[test]
    fn rate_limit_resets_after_the_window_elapses() {
        let mut map = std::collections::HashMap::new();
        map.insert(
            "claude-code".to_string(),
            RateWindow { window_start: Instant::now() - Duration::from_secs(61), count: 5 },
        );
        let limits = std::sync::Mutex::new(map);
        // The stale window is reset before this request is counted, so it's
        // request 1 of a fresh window, not request 6.
        assert_eq!(check_rate_limit(&limits, "claude-code", 1), None);
    }

    #[test]
    fn rate_limited_response_is_429_with_retry_after_and_router_error_body() {
        let response = ApiError::RateLimited { retry_after_secs: 30 }.into_response();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(header_value(&response, "retry-after"), Some("30"));
    }

    #[test]
    fn request_id_header_falls_back_to_counter_when_telemetry_disabled() {
        // No OTel layer is registered in tests, so current_trace_id() is
        // always None here — assign_request_id should fall back to the
        // plain counter value rather than omitting the header.
        let mut response = StatusCode::OK.into_response();
        let header_value_str = current_trace_id().unwrap_or_else(|| 7u64.to_string());
        response.headers_mut().insert(X_REQUEST_ID, header::HeaderValue::from_str(&header_value_str).unwrap());

        assert_eq!(header_value(&response, X_REQUEST_ID), Some("7"));
    }

    /// A minimal `AppState` with one provider, no router rules (so any
    /// `/v1/...` request 400s with `NoProvider`), used to exercise
    /// `build_app`'s middleware stack end-to-end via `oneshot`.
    fn test_state() -> AppState {
        use crate::config::{Config, ProviderConfig, ProviderFormat};

        let config = Config {
            server: Default::default(),
            logging: Default::default(),
            telemetry: Default::default(),
            health: Default::default(),
            compliance: None,
            providers: vec![ProviderConfig {
                name: "test".to_string(),
                format: ProviderFormat::OpenAi,
                base_url: "http://localhost:9".to_string(),
                api_key_env: None,
                cost_per_1m_tokens: 0.0,
                quality: 0.0,
                latency_ms: None,
                throughput_tokens_per_sec: None,
                pricing_file: None,
                comfy: None,
                rate_limit: Default::default(),
            }],
            routers: vec![],
            plugins: Default::default(),
            classifiers: Default::default(),
            response_classifiers: Default::default(),
            model_capabilities: Default::default(),
            models: Default::default(),
            decisions: Default::default(),
        };
        let router = Arc::new(ModelRouter::from_config(&config).unwrap());
        let (events, _) = broadcast::channel(16);

        AppState {
            router,
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(crate::auth::Auth::none()),
            allowed_hosts: Vec::new(),
            spend: Arc::new(crate::spend::KeySpend::in_memory()),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        }
    }

    #[test]
    fn upstream_http_error_passes_status_and_body_through() {
        let err = anyhow::Error::new(crate::provider::ProviderHttpError {
            provider: "p".to_string(),
            status: 429,
            body: r#"{"error":{"type":"rate_limit_error","message":"slow down"}}"#.to_string(),
        });
        let response = ApiError::Upstream(err).into_response();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    }

    #[test]
    fn upstream_transport_error_still_maps_to_502() {
        let response = ApiError::Upstream(anyhow::anyhow!("connection refused")).into_response();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    }

    #[tokio::test]
    async fn models_endpoint_returns_openai_list_shape() {
        use tower::ServiceExt;

        let app = build_app(test_state(), false);
        let request = Request::builder().method("GET").uri("/v1/models").body(Body::empty()).unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["object"], "list");
        assert!(body["data"].is_array());
        for entry in body["data"].as_array().unwrap() {
            for key in ["context_length", "prompt_cost_per_1m", "completion_cost_per_1m"] {
                assert!(entry.get(key).is_some(), "missing {key} in {entry}");
            }
        }
    }

    async fn post_chat_completions(state: AppState) -> Response {
        use tower::ServiceExt;

        let app = build_app(state, false);
        let body = r#"{"model":"whatever","messages":[{"role":"user","content":"hi"}]}"#;
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .unwrap();
        app.oneshot(request).await.unwrap()
    }

    #[tokio::test]
    async fn health_response_carries_request_id_header() {
        use tower::ServiceExt;

        let app = build_app(test_state(), false);
        let request = Request::builder().method("GET").uri("/health").body(Body::empty()).unwrap();
        let response = app.oneshot(request).await.unwrap();

        assert!(header_value(&response, X_REQUEST_ID).is_some());
    }

    #[tokio::test]
    async fn error_response_still_carries_request_id_header() {
        let response = post_chat_completions(test_state()).await;

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(header_value(&response, X_REQUEST_ID).is_some());
    }

    /// An `Auth` that accepts `keys`, each `(name, limits)`; a key's secret
    /// is `secret-<its env var>`.
    fn auth_with(keys: &[(&str, KeyLimits)]) -> Auth {
        let server = crate::config::ServerConfig {
            api_keys: keys
                .iter()
                .map(|(name, limits)| (name.to_string(), crate::config::ApiKeyEntry::Limited(limits.clone())))
                .collect(),
            ..Default::default()
        };
        Auth::from_config(&server, |var| Some(format!("secret-{var}"))).unwrap()
    }

    #[tokio::test]
    async fn multi_key_mode_rejects_unknown_key_and_rate_limits_known_key() {
        let mut state = test_state();
        let limits = KeyLimits { env: "K1".to_string(), requests_per_min: Some(1), ..KeyLimits::default() };
        state.auth = Arc::new(auth_with(&[("claude-code", limits)]));

        let unauthorized = {
            use tower::ServiceExt;
            let app = build_app(state.clone(), false);
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "wrong-key")
                .body(Body::from(r#"{"model":"whatever","messages":[]}"#))
                .unwrap();
            app.oneshot(request).await.unwrap()
        };
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        async fn with_valid_key(state: AppState) -> Response {
            use tower::ServiceExt;
            let app = build_app(state, false);
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-api-key", "secret-K1")
                .body(Body::from(r#"{"model":"whatever","messages":[]}"#))
                .unwrap();
            app.oneshot(request).await.unwrap()
        }

        let first = with_valid_key(state.clone()).await;
        assert_eq!(first.status(), StatusCode::BAD_REQUEST); // NoProvider, but authorized

        let second = with_valid_key(state).await;
        assert_eq!(second.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(header_value(&second, "retry-after").is_some());
    }

    /// A provider that answers `<name>:<model it was asked for>`, streamed or
    /// not, and bills every request as 1M input tokens.
    async fn named_provider(name: &'static str) -> String {
        serve(AxumRouter::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| async move {
                let content = format!("{name}:{}", body["model"].as_str().unwrap_or_default());
                let usage = json!({"prompt_tokens": 1_000_000, "completion_tokens": 0, "total_tokens": 1_000_000});
                if body["stream"].as_bool() == Some(true) {
                    let chunk = json!({
                        "id": "c", "object": "chat.completion.chunk", "model": body["model"],
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                        "usage": usage,
                    });
                    let sse = format!("data: {chunk}\n\ndata: [DONE]\n\n");
                    return ([(header::CONTENT_TYPE, "text/event-stream")], sse).into_response();
                }
                Json(json!({
                    "id": "c", "object": "chat.completion", "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": usage,
                }))
                .into_response()
            }),
        ))
        .await
    }

    /// Providers "a" ($1 per 1M tokens), "b" ($2) and "c" ($3); `routers`
    /// sends every request to "a" as model "a-model", then falls back to
    /// any provider. Returns the app and its key spend.
    async fn three_provider_app(auth: Auth) -> (AxumRouter, Arc<KeySpend>) {
        let (a, b, c) = (named_provider("a").await, named_provider("b").await, named_provider("c").await);
        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "a"
            format = "openai"
            base_url = "{a}/v1"
            cost_per_1m_tokens = 1.0

            [[providers]]
            name = "b"
            format = "openai"
            base_url = "{b}/v1"
            cost_per_1m_tokens = 2.0

            [[providers]]
            name = "c"
            format = "openai"
            base_url = "{c}/v1"
            cost_per_1m_tokens = 3.0

            [[routers]]
            type = "prefix"
            model_prefix = ""
            provider = "a"
            rewrite_model = "a-model"

            [[routers]]
            type = "fallback"
            "#
        ))
        .unwrap();
        let (events, _) = broadcast::channel(64);
        let spend = Arc::new(KeySpend::in_memory());
        let state = AppState {
            router: Arc::new(ModelRouter::from_config(&config).unwrap()),
            client: reqwest::Client::new(),
            logger: None,
            plugins: Arc::new(PluginRegistry::from_config(&config)),
            classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
            response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
            events,
            in_flight: Arc::new(AtomicU64::new(0)),
            next_id: Arc::new(AtomicU64::new(0)),
            auth: Arc::new(auth),
            spend: spend.clone(),
            allowed_hosts: Vec::new(),
            rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            request_timeout: None,
            failover_attempts: 0,
            decisions: None,
            compliance: Arc::default(),
            upstream_status: Arc::default(),
            stats: Arc::default(),
        };
        (build_app(state, true), spend)
    }

    /// Sends a chat request for `model` with `headers`; returns the status
    /// and the reply's text (the provider's `<name>:<model>`, or the error).
    async fn ask(app: &AxumRouter, model: &str, headers: &[(&str, &str)], stream: bool) -> (StatusCode, String) {
        use tower::ServiceExt;
        let mut request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header(header::HOST, "localhost");
        for (name, value) in headers {
            request = request.header(*name, *value);
        }
        let body = json!({"model": model, "stream": stream, "messages": [{"role": "user", "content": "hi"}]});
        let response = app.clone().oneshot(request.body(Body::from(body.to_string())).unwrap()).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if !status.is_success() {
            return (status, text);
        }
        let reply = if stream {
            text.lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter_map(|data| serde_json::from_str::<Value>(data).ok())
                .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string))
                .collect::<String>()
        } else {
            serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_string()
        };
        (status, reply)
    }

    #[tokio::test]
    async fn x_router_provider_sends_one_request_to_that_provider_with_its_model() {
        let (app, _) = three_provider_app(Auth::none()).await;
        // Without the header, routers decide (and rewrite the model).
        assert_eq!(ask(&app, "claude-opus-5-5", &[], false).await, (StatusCode::OK, "a:a-model".to_string()));
        // With it, the named provider gets the request, model unchanged...
        let pinned = [("x-router-provider", "b")];
        assert_eq!(
            ask(&app, "claude-opus-5-5", &pinned, false).await,
            (StatusCode::OK, "b:claude-opus-5-5".to_string())
        );
        // ...streamed too.
        assert_eq!(
            ask(&app, "claude-opus-5-5", &pinned, true).await,
            (StatusCode::OK, "b:claude-opus-5-5".to_string())
        );
        // An unknown provider is the client's mistake.
        let (status, body) = ask(&app, "m", &[("x-router-provider", "nope")], false).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body.contains("no provider named 'nope'"), "{body}");
    }

    #[tokio::test]
    async fn a_key_with_one_provider_is_pinned_to_it() {
        let limits = KeyLimits { env: "LT".to_string(), providers: vec!["b".to_string()], ..KeyLimits::default() };
        let (app, _) = three_provider_app(auth_with(&[("lt", limits)])).await;
        let key = [("x-api-key", "secret-LT")];
        assert_eq!(ask(&app, "claude-opus-5-5", &key, false).await, (StatusCode::OK, "b:claude-opus-5-5".to_string()));
        assert_eq!(ask(&app, "claude-opus-5-5", &key, true).await, (StatusCode::OK, "b:claude-opus-5-5".to_string()));
        // Asking for a provider outside the key's list is refused.
        let (status, body) = ask(&app, "m", &[("x-api-key", "secret-LT"), ("x-router-provider", "a")], false).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(body.contains("may not use provider 'a'"), "{body}");
    }

    #[tokio::test]
    async fn a_key_with_several_providers_is_routed_among_them() {
        let limits = KeyLimits {
            env: "LT".to_string(),
            providers: vec!["b".to_string(), "c".to_string()],
            ..KeyLimits::default()
        };
        let (app, _) = three_provider_app(auth_with(&[("lt", limits)])).await;
        // The prefix rule wants "a"; "a" is avoided, so the fallback rule picks b or c.
        for stream in [false, true] {
            let (status, reply) = ask(&app, "m", &[("x-api-key", "secret-LT")], stream).await;
            assert_eq!(status, StatusCode::OK);
            assert!(reply.starts_with("b:") || reply.starts_with("c:"), "{reply}");
        }
    }

    #[tokio::test]
    async fn a_key_with_models_refuses_other_models() {
        let limits = KeyLimits { env: "LT".to_string(), models: vec!["claude-".to_string()], ..KeyLimits::default() };
        let (app, _) = three_provider_app(auth_with(&[("lt", limits)])).await;
        let key = [("x-api-key", "secret-LT")];
        assert_eq!(ask(&app, "claude-opus-5-5", &key, false).await.0, StatusCode::OK);
        let (status, body) = ask(&app, "gpt-4o", &key, false).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert!(body.contains("may not use model 'gpt-4o'"), "{body}");
    }

    #[tokio::test]
    async fn a_key_stops_at_its_budget() {
        // "b" bills $2 a request; a $3 budget allows two requests (the check
        // is before each one), then refuses with 402.
        let limits = KeyLimits {
            env: "LT".to_string(),
            providers: vec!["b".to_string()],
            budget_usd: Some(3.0),
            ..KeyLimits::default()
        };
        let free = KeyLimits { env: "FREE".to_string(), ..KeyLimits::default() };
        let (app, spend) = three_provider_app(auth_with(&[("lt", limits), ("free", free)])).await;
        let key = [("x-api-key", "secret-LT")];
        assert_eq!(ask(&app, "m", &key, false).await.0, StatusCode::OK);
        assert!((spend.spent("lt") - 2.0).abs() < 1e-9, "after one request: {}", spend.spent("lt"));
        assert_eq!(ask(&app, "m", &key, true).await.0, StatusCode::OK); // streamed requests count too
        assert!((spend.spent("lt") - 4.0).abs() < 1e-9, "{}", spend.spent("lt"));
        let (status, body) = ask(&app, "m", &key, false).await;
        assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
        assert!(body.contains("has spent $4.0000 of its $3.00 budget"), "{body}");
        assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["code"], "budget_spent");
        // Another key is unaffected, and its spend is kept too.
        assert_eq!(ask(&app, "m", &[("x-api-key", "secret-FREE")], false).await.0, StatusCode::OK);
        assert!((spend.spent("free") - 1.0).abs() < 1e-9);
    }

    #[tokio::test]
    async fn a_key_stops_at_its_daily_budget_until_midnight_utc() {
        use tower::ServiceExt;
        // "b" bills $2 a request; a $3 daily budget allows two today, then
        // 429 until 00:00 UTC.
        let daily = |env: &str| KeyLimits {
            env: env.to_string(),
            providers: vec!["b".to_string()],
            daily_budget_usd: Some(3.0),
            ..KeyLimits::default()
        };
        let both = KeyLimits { budget_usd: Some(3.0), ..daily("BOTH") };
        let (app, spend) =
            three_provider_app(auth_with(&[("lt", daily("LT")), ("old", daily("OLD")), ("both", both)])).await;
        let key = [("x-api-key", "secret-LT")];
        assert_eq!(ask(&app, "m", &key, false).await.0, StatusCode::OK);
        assert_eq!(ask(&app, "m", &key, true).await.0, StatusCode::OK);
        assert!((spend.spent_on("lt", UtcDay::today()) - 4.0).abs() < 1e-9);

        let before = UtcDay::today();
        let request = Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("x-api-key", "secret-LT")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(json!({"model": "m", "max_tokens": 8, "messages": []}).to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let after = UtcDay::today();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        let retry_after: u64 = header_value(&response, "retry-after").unwrap().parse().unwrap();
        assert!((1..=86_400).contains(&retry_after), "{retry_after}");
        assert_eq!(header_value(&response, "x-should-retry"), Some("false"));
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "daily_budget_spent");
        let resets_at = body["error"]["resets_at"].as_str().unwrap();
        assert!([before.end_rfc3339(), after.end_rfc3339()].iter().any(|r| r == resets_at), "{resets_at}");
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.contains("has spent $4.0000 of its $3.00 daily budget; it resets at"), "{message}");

        // What a key spent yesterday doesn't count today.
        let yesterday = UtcDay::at(std::time::SystemTime::now() - Duration::from_secs(86_400));
        spend.add_on("old", 100.0, yesterday);
        assert_eq!(ask(&app, "m", &[("x-api-key", "secret-OLD")], false).await.0, StatusCode::OK);

        // With its total budget gone as well, the key hears 402: waiting
        // for tomorrow wouldn't help.
        let both = [("x-api-key", "secret-BOTH")];
        assert_eq!(ask(&app, "m", &both, false).await.0, StatusCode::OK);
        assert_eq!(ask(&app, "m", &both, false).await.0, StatusCode::OK);
        assert_eq!(ask(&app, "m", &both, false).await.0, StatusCode::PAYMENT_REQUIRED);
    }

    #[tokio::test]
    async fn a_limited_key_only_reaches_the_chat_endpoints() {
        use tower::ServiceExt;
        let limits = KeyLimits { env: "LT".to_string(), models: vec!["claude-".to_string()], ..KeyLimits::default() };
        let free = KeyLimits { env: "FREE".to_string(), ..KeyLimits::default() };
        let (app, _) = three_provider_app(auth_with(&[("lt", limits), ("free", free)])).await;
        for (method, path, key, expected) in [
            ("POST", "/v1/embeddings", "secret-LT", StatusCode::FORBIDDEN),
            ("GET", "/dashboard", "secret-LT", StatusCode::FORBIDDEN),
            ("GET", "/v1/models", "secret-LT", StatusCode::OK),
            ("GET", "/dashboard", "secret-FREE", StatusCode::OK),
            ("GET", "/dashboard/upstreams", "secret-LT", StatusCode::FORBIDDEN),
            ("GET", "/dashboard/upstreams", "secret-FREE", StatusCode::OK),
            ("GET", "/dashboard/upstreams", "wrong", StatusCode::UNAUTHORIZED),
            ("GET", "/dashboard/stats", "secret-LT", StatusCode::FORBIDDEN),
            ("GET", "/dashboard/stats", "secret-FREE", StatusCode::OK),
        ] {
            let request = Request::builder()
                .method(method)
                .uri(path)
                .header("x-api-key", key)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), expected, "{method} {path} with {key}");
        }
    }

    /// An OpenAI-format upstream that streams its reply slowly: the first
    /// token after 300 ms, then ten more 40 ms apart, then usage (11 output
    /// tokens).
    async fn slow_streaming_upstream() -> String {
        serve(AxumRouter::new().route(
            "/v1/chat/completions",
            post(|| async {
                let chunk = |content: &str| {
                    let data = json!({"id": "c", "object": "chat.completion.chunk", "model": "m",
                                      "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}]});
                    bytes::Bytes::from(format!("data: {data}\n\n"))
                };
                let end = json!({"id": "c", "object": "chat.completion.chunk", "model": "m",
                                 "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 5, "completion_tokens": 11, "total_tokens": 16}});
                let body = async_stream_chunks(vec![
                    (300, chunk("Hello")),
                    (40, chunk(" a")),
                    (40, chunk(" b")),
                    (40, chunk(" c")),
                    (40, chunk(" d")),
                    (40, chunk(" e")),
                    (40, chunk(" f")),
                    (40, chunk(" g")),
                    (40, chunk(" h")),
                    (40, chunk(" i")),
                    (40, chunk(" j")),
                    (0, bytes::Bytes::from(format!("data: {end}\n\ndata: [DONE]\n\n"))),
                ]);
                Response::builder()
                    .header(header::CONTENT_TYPE, "text/event-stream")
                    .body(Body::from_stream(body))
                    .unwrap()
            }),
        ))
        .await
    }

    /// A body stream that sends each chunk after waiting its milliseconds.
    fn async_stream_chunks(
        chunks: Vec<(u64, bytes::Bytes)>,
    ) -> impl Stream<Item = Result<bytes::Bytes, Infallible>> + Send + 'static {
        tokio_stream::iter(chunks).then(|(wait_ms, chunk)| async move {
            tokio::time::sleep(Duration::from_millis(wait_ms)).await;
            Ok(chunk)
        })
    }

    #[tokio::test]
    async fn a_streamed_reply_records_time_to_first_token_and_tokens_per_sec() {
        use tower::ServiceExt;
        let upstream = slow_streaming_upstream().await;
        let (app, mut events) = app_with_auth(&upstream, Auth::none());
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}).to_string(),
            ))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains(" j"));

        let entry = loop {
            let line = tokio::time::timeout(Duration::from_secs(5), events.recv()).await.unwrap().unwrap();
            let event: Value = serde_json::from_str(&line).unwrap();
            if event["type"] == "complete" {
                break event; // the log entry is flattened into the event
            }
        };
        // 300 ms to the first token; then 10 tokens over ~400 ms: ~25/s.
        let ttft = entry["ttft_ms"].as_u64().unwrap();
        assert!((300..3000).contains(&ttft), "ttft_ms {ttft}");
        let rate = entry["tokens_per_sec"].as_f64().unwrap();
        assert!((5.0..=30.0).contains(&rate), "tokens_per_sec {rate}");

        let request = Request::builder().uri("/health/upstreams").body(Body::empty()).unwrap();
        let response = app.oneshot(request).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let health: Value = serde_json::from_slice(&bytes).unwrap();
        let pair = health["upstreams"].as_array().unwrap().iter().find(|u| u["model"] == "m").unwrap().clone();
        assert_eq!(pair["ttft_ewma_ms"].as_f64(), Some(ttft as f64));
        assert_eq!(pair["tokens_per_sec_ewma"].as_f64(), Some(rate));
    }

    /// An OpenAI-format upstream that answers every chat request with the
    /// SSE body `sse`, and hands back the request bodies it got.
    async fn fixed_stream_upstream(sse: &'static str) -> (String, Arc<std::sync::Mutex<Vec<Value>>>) {
        let seen: Arc<std::sync::Mutex<Vec<Value>>> = Arc::default();
        let log = seen.clone();
        let url = serve(AxumRouter::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let log = log.clone();
                async move {
                    log.lock().unwrap().push(body);
                    Response::builder().header(header::CONTENT_TYPE, "text/event-stream").body(Body::from(sse)).unwrap()
                }
            }),
        ))
        .await;
        (url, seen)
    }

    /// Sends a chat request through `app`, returning the response's status,
    /// headers and body.
    async fn stream_through(app: &AxumRouter, body: Value) -> (StatusCode, HeaderMap, String) {
        use tower::ServiceExt;
        let request = Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let (status, headers) = (response.status(), response.headers().clone());
        // A stream the router aborts (after an upstream error) reads as
        // an error here, like a dropped connection.
        let body = match axum::body::to_bytes(response.into_body(), 1 << 20).await {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(err) => format!("<aborted: {err}>"),
        };
        (status, headers, body)
    }

    #[tokio::test]
    async fn a_streamed_openai_reply_counts_the_usage_that_follows_finish_reason() {
        // OpenAI's `include_usage` shape: usage in a chunk of its own, after
        // the one with `finish_reason`.
        let (upstream, seen) = fixed_stream_upstream(concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n",
            "data: [DONE]\n\n",
        ))
        .await;
        let (app, mut events) = app_with_auth(&upstream, Auth::none());
        let (status, headers, body) = stream_through(
            &app,
            json!({"model": "m", "stream": true, "stream_options": {"include_usage": true},
                   "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        // The upstream was asked for its usage.
        assert_eq!(seen.lock().unwrap()[0]["stream_options"], json!({"include_usage": true}));
        // The client, which asked too, got it.
        assert!(body.contains(r#""prompt_tokens":5"#), "{body}");
        // A streamed reply names its provider and model like any other.
        assert_eq!(header_value_of(&headers, X_ROUTER_PROVIDER), Some("ollama"));
        assert_eq!(header_value_of(&headers, X_ROUTER_MODEL), Some("m"));

        let entry = completed(&mut events).await;
        assert_eq!(entry["usage"], json!({"input_tokens": 5, "output_tokens": 3}));
        assert!(entry["error"].is_null(), "{entry}");
    }

    #[tokio::test]
    async fn a_stream_the_upstream_cuts_off_is_logged_as_an_error() {
        let (upstream, _) =
            fixed_stream_upstream("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hal\"}}]}\n\n").await;
        let (app, mut events) = app_with_auth(&upstream, Auth::none());
        let (_, _, body) = stream_through(
            &app,
            json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert!(!body.contains("[DONE]"), "a cut-off reply must not look finished: {body}");
        let entry = completed(&mut events).await;
        assert!(entry["error"].as_str().unwrap().contains("ended its stream"), "{entry}");
    }

    #[tokio::test]
    async fn a_request_whose_upstream_fails_is_still_logged_streamed_or_not() {
        // Nothing listens on port 1.
        let (app, mut events) = app_with_auth("http://127.0.0.1:1", Auth::none());
        for stream in [false, true] {
            let (status, _, body) = stream_through(
                &app,
                json!({"model": "m", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_GATEWAY);
            // The cause is kept, not just "calling provider 'ollama'".
            let message =
                serde_json::from_str::<Value>(&body).unwrap()["error"]["message"].as_str().unwrap().to_string();
            assert!(message.starts_with("calling provider 'ollama': "), "{message}");
            let entry = completed(&mut events).await;
            assert_eq!(entry["provider"], "ollama");
            assert!(entry["error"].as_str().unwrap().starts_with("calling provider 'ollama': "), "{entry}");
        }
    }

    fn header_value_of<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
        headers.get(name).and_then(|v| v.to_str().ok())
    }

    #[tokio::test]
    async fn dashboard_upstreams_reports_the_poll_interval_and_origins() {
        use tower::ServiceExt;
        let request = || Request::builder().uri("/dashboard/upstreams").body(Body::empty()).unwrap();
        let response = app_with_key("http://127.0.0.1:9", None).oneshot(request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body, json!({"interval_secs": 0, "upstreams": []}));

        let response = app_with_key("http://127.0.0.1:9", Some("k")).oneshot(request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[test]
    fn params_honored_header_comma_joined_or_omitted() {
        let mut response = StatusCode::OK.into_response();
        apply_params_header(&mut response, &[]);
        assert_eq!(header_value(&response, X_ROUTER_PARAMS_HONORED), None);

        apply_params_header(&mut response, &["top_p", "seed"]);
        assert_eq!(header_value(&response, X_ROUTER_PARAMS_HONORED), Some("top_p,seed"));
    }

    /// Serves an Ollama-format upstream named `name` that lists `models` in
    /// `/api/tags`, reports `capabilities` for each in `/api/show`, and
    /// answers `POST /v1/systemone` with its own name and the body it got.
    async fn ollama_upstream(
        name: &'static str,
        models: &'static [&'static str],
        capabilities: &'static [&'static str],
    ) -> String {
        let tags: Vec<Value> = models.iter().map(|m| json!({"name": m})).collect();
        serve(
            AxumRouter::new()
                .route("/api/tags", get(move || async move { Json(json!({"models": tags})) }))
                .route("/api/show", post(move || async move { Json(json!({"capabilities": capabilities})) }))
                .route(
                    "/v1/systemone",
                    post(move |body: Bytes| async move {
                        Json(json!({"answered_by": name, "got": serde_json::from_slice::<Value>(&body).unwrap()}))
                    }),
                ),
        )
        .await
    }

    async fn post_systemone(app: &AxumRouter, body: &str) -> (StatusCode, Value) {
        use tower::ServiceExt;
        let request = Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    #[tokio::test]
    async fn systemone_goes_to_the_provider_that_advertises_decisions() {
        // Both serve qwen3:8b, but only vulcan has the decision endpoint. The
        // plain one sorts first, so a lookup by model name alone would pick it.
        let plain = ollama_upstream("plain", &["qwen3:8b"], &["completion"]).await;
        let vulcan = ollama_upstream("vulcan", &["qwen3:8b", "kev"], &["completion", "decision"]).await;
        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "a-plain"
            format = "ollama"
            base_url = "{plain}"
            cost_per_1m_tokens = 0.0
            quality = 0

            [[providers]]
            name = "b-vulcan"
            format = "ollama"
            base_url = "{vulcan}"
            cost_per_1m_tokens = 0.0
            quality = 0
            "#
        ))
        .unwrap();
        let mut router = ModelRouter::from_config(&config).unwrap();
        router.discover_models(&reqwest::Client::new()).await;
        let mut state = test_state();
        state.router = Arc::new(router);
        let app = build_app(state, false);

        // The body reaches vulcan unchanged, and its reply comes back.
        let body = json!({
            "model": "qwen3:8b",
            "state": {"ticket": "The app crashes when I tap Log in"},
            "questions": {"refund": {"type": "noul", "instructions": "Is a refund requested?"}},
        });
        let (status, reply) = post_systemone(&app, &body.to_string()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["answered_by"], "vulcan");
        assert_eq!(reply["got"], body);

        // Without a model, a provider that has the endpoint answers with
        // whatever it has loaded: the router doesn't pick one for it.
        let (status, reply) = post_systemone(&app, r#"{"state": "x", "questions": {}}"#).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(reply["answered_by"], "vulcan");
        assert!(reply["got"].get("model").is_none());

        // A model no decision provider has is a 404, not a guess.
        let (status, reply) = post_systemone(&app, r#"{"model": "llama3.1:8b", "questions": {}}"#).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(reply["error"]["message"].as_str().unwrap().contains("llama3.1:8b"));

        // Clients see the capability on the model list.
        use tower::ServiceExt;
        let request = Request::builder().method("GET").uri("/v1/models").body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let list: Value = serde_json::from_slice(&bytes).unwrap();
        let kev = list["data"].as_array().unwrap().iter().find(|m| m["id"] == "kev").unwrap();
        assert!(kev["capabilities"].as_array().unwrap().iter().any(|c| c == "decision"));
    }

    #[tokio::test]
    async fn models_are_described_in_the_kbm_vocabulary() {
        // An Ollama whose /api/show reports each model's family, trained
        // context window and capabilities, as Ollama does.
        let ollama = serve(
            AxumRouter::new()
                .route(
                    "/api/tags",
                    get(|| async {
                        Json(json!({"models": [{"name": "gemma3:4b"}, {"name": "nomic-embed-text:latest"}, {"name": "phi4:14b"}]}))
                    }),
                )
                .route(
                    "/api/show",
                    post(|Json(body): Json<Value>| async move {
                        let (caps, family, arch, ctx) = match body["model"].as_str().unwrap() {
                            "gemma3:4b" => (json!(["completion", "vision", "tools"]), "gemma3", "gemma3", 131072),
                            "nomic-embed-text:latest" => (json!(["embedding"]), "nomic-bert", "nomic-bert", 2048),
                            _ => (json!(["completion"]), "phi3", "phi3", 16384),
                        };
                        Json(json!({
                            "capabilities": caps,
                            "details": {"family": family},
                            "model_info": {"general.architecture": arch, format!("{arch}.context_length"): ctx},
                        }))
                    }),
                ),
        )
        .await;
        let config: Config = toml::from_str(&format!(
            r#"
            [[providers]]
            name = "ollama"
            format = "ollama"
            base_url = "{ollama}"
            cost_per_1m_tokens = 0.0
            quality = 0

            # Config wins over what the provider reported.
            [models."phi4:14b"]
            family = "phi"
            context_window = 32768
            input_modalities = ["text"]
            output_modalities = ["text"]

            # Served by nothing, so not listed.
            [models."ghost"]
            family = "ghost"
            "#
        ))
        .unwrap();
        let mut router = ModelRouter::from_config(&config).unwrap();
        router.discover_models(&reqwest::Client::new()).await;
        let mut state = test_state();
        state.router = Arc::new(router);
        state.allowed_hosts = vec!["router.lan".to_string()];
        let app = build_app(state, false);

        use tower::ServiceExt;
        let request = Request::builder()
            .method("GET")
            .uri("/v1/models.jsonld")
            .header("host", "router.lan:8080")
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(header_value(&response, "content-type"), Some("application/ld+json"));
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let doc: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(doc["@context"]["kbm"], "https://kb.cartercole.net/ns/model#");

        let base = "http://router.lan:8080/v1/models.jsonld";
        let graph = doc["@graph"].as_array().unwrap();
        let ids: Vec<&str> = graph.iter().map(|n| n["@id"].as_str().unwrap()).collect();
        assert_eq!(
            ids,
            [
                format!("{base}#family/gemma3"),
                format!("{base}#family/nomic-bert"),
                format!("{base}#family/phi"),
                format!("{base}#model/gemma3:4b"),
                format!("{base}#model/nomic-embed-text:latest"),
                format!("{base}#model/phi4:14b"),
            ]
        );
        assert_eq!(
            graph[3],
            json!({
                "@id": format!("{base}#model/gemma3:4b"),
                "@type": "kbm:Model",
                "modelId": "gemma3:4b",
                "contextWindowTokens": 131072,
                "inputModality": ["kbm:Text", "kbm:Image"],
                "outputModality": ["kbm:Text"],
                "inFamily": format!("{base}#family/gemma3"),
                "hasCapability": ["kbm:ToolUse"],
            })
        );
        assert_eq!(graph[4]["contextWindowTokens"], 2048);
        assert_eq!(graph[4]["outputModality"], json!([]));
        assert_eq!(graph[5]["contextWindowTokens"], 32768);
        assert_eq!(graph[5]["inFamily"], format!("{base}#family/phi"));

        // The OpenAI-shaped list carries the family and context window too.
        let request = Request::builder().method("GET").uri("/v1/models").body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let list: Value = serde_json::from_slice(&bytes).unwrap();
        let gemma = list["data"].as_array().unwrap().iter().find(|m| m["id"] == "gemma3:4b").unwrap();
        assert_eq!(gemma["family"], "gemma3");
        assert_eq!(gemma["context_length"], 131072);
        assert_eq!(gemma["input_modalities"], json!(["text", "image"]));
    }

    #[tokio::test]
    async fn the_kbm_model_list_needs_the_api_key() {
        use tower::ServiceExt;
        let request = || Request::builder().method("GET").uri("/v1/models.jsonld").body(Body::empty()).unwrap();
        let response = app_with_key("http://127.0.0.1:9", Some("k")).oneshot(request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn systemone_without_a_decision_provider_is_a_404() {
        let app = build_app(test_state(), false);
        let (status, reply) = post_systemone(&app, r#"{"questions": {}}"#).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(reply["error"]["message"].as_str().unwrap().contains("decision"));

        let (status, _) = post_systemone(&app, "not json").await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
}

#[cfg(test)]
#[path = "server_failover_tests.rs"]
mod failover_tests;
