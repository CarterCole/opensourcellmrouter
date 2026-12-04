//! Upstream status (`llm-upstream-status/1`, see `docs/upstream-status.md`):
//! servers behind `openai` and `ollama` providers that say what they are doing
//! right now (the requests they're running and queueing, the models they have
//! loaded, the model swaps their queue will cause) at
//! `GET /.well-known/llm-upstream-status`. The router finds the ones that do
//! on its own, polls them every `[server] upstream_status_secs`, serves the
//! documents unchanged at `GET /dashboard/upstreams`, and reports them as
//! `router.upstream.queue.*` and `router.upstream.models.*` gauges.
//!
//! An *origin* is a provider's `base_url` without a trailing `/v1`, so two
//! providers on one server (an `openai` one at `.../v1` and an `ollama` one at
//! the root) share one status.
//!
//! ```text
//!   discovery ──200 + spec──▶ polled every upstream_status_secs
//!      ▲  │                        │
//!      │  └─anything else: again   └─3 failed polls in a row: again in 5s,
//!      │    in 10 minutes            doubling up to 10 minutes
//!      └───────────────────────────────┘
//! ```

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;

use crate::config::ProviderFormat;

/// The spec this router reads. A document is accepted when its `spec` is this,
/// or this plus a minor version (`llm-upstream-status/1.2`).
pub const SPEC: &str = "llm-upstream-status/1";

/// Where an origin serves its status.
pub const PATH: &str = "/.well-known/llm-upstream-status";

/// How long an origin that didn't answer waits for the next discovery round.
const REDISCOVER: Duration = Duration::from_secs(600);
/// How soon an origin that stopped answering is asked again (it was probably
/// restarted); doubles each time it still doesn't answer, up to
/// [`REDISCOVER`].
const RECOVER: Duration = Duration::from_secs(5);
/// Polls that may fail in a row before an origin goes back to discovery.
const MAX_FAILED_POLLS: u32 = 3;
/// Deadline for one fetch, body included.
const FETCH_TIMEOUT: Duration = Duration::from_secs(5);
/// A bigger document is refused.
const MAX_DOCUMENT_BYTES: usize = 1 << 20;

/// Where the router asks `base_url`'s server for its status: `base_url`
/// without a trailing `/` or `/v1`. `None` for formats other than `openai` and
/// `ollama`.
pub fn origin_of(format: ProviderFormat, base_url: &str) -> Option<String> {
    if !matches!(format, ProviderFormat::OpenAi | ProviderFormat::Ollama) {
        return None;
    }
    let url = base_url.trim_end_matches('/');
    let url = url.strip_suffix("/v1").unwrap_or(url).trim_end_matches('/');
    (!url.is_empty()).then(|| url.to_string())
}

/// Every origin's status, as last fetched. Built once at startup;
/// [`UpstreamStatus::spawn`] starts the polling.
pub struct UpstreamStatus {
    /// Between polls of a supported origin. Zero: off.
    interval: Duration,
    rediscover: Duration,
    recover: Duration,
    origins: Vec<Origin>,
}

struct Origin {
    url: String,
    /// The providers whose `base_url` leads here, in config order.
    providers: Vec<String>,
    state: Mutex<OriginState>,
}

#[derive(Default)]
struct OriginState {
    supported: bool,
    /// Router clock, Unix ms, of the last document fetched.
    fetched_ms: Option<u64>,
    /// Why the last fetch failed; cleared by the next that works.
    error: Option<String>,
    /// The last document, while the origin is supported.
    status: Option<Value>,
    failed_polls: u32,
}

/// One origin, as `GET /dashboard/upstreams` reports it.
#[derive(Debug, Clone, Serialize)]
pub struct OriginSnapshot {
    pub origin: String,
    pub providers: Vec<String>,
    pub supported: bool,
    pub fetched_ms: Option<u64>,
    pub error: Option<String>,
    /// The upstream's document, verbatim.
    pub status: Option<Value>,
}

impl UpstreamStatus {
    /// One origin per distinct [`origin_of`] among `providers` (name, format,
    /// base URL), in the order they come. None when `interval_secs` is 0.
    pub fn new<'a>(
        providers: impl IntoIterator<Item = (&'a str, ProviderFormat, &'a str)>,
        interval_secs: u64,
    ) -> Self {
        let mut origins: Vec<Origin> = Vec::new();
        if interval_secs > 0 {
            for (name, format, base_url) in providers {
                let Some(url) = origin_of(format, base_url) else { continue };
                match origins.iter_mut().find(|o| o.url == url) {
                    Some(origin) => origin.providers.push(name.to_string()),
                    None => origins.push(Origin { url, providers: vec![name.to_string()], state: Mutex::default() }),
                }
            }
        }
        UpstreamStatus {
            interval: Duration::from_secs(interval_secs),
            rediscover: REDISCOVER,
            recover: RECOVER,
            origins,
        }
    }

    /// No origins, nothing polled.
    pub fn disabled() -> Self {
        Self::new([], 0)
    }

    pub fn interval_secs(&self) -> u64 {
        self.interval.as_secs()
    }

    pub fn snapshot(&self) -> Vec<OriginSnapshot> {
        self.origins
            .iter()
            .map(|o| {
                let s = o.state.lock().unwrap();
                OriginSnapshot {
                    origin: o.url.clone(),
                    providers: o.providers.clone(),
                    supported: s.supported,
                    fetched_ms: s.fetched_ms,
                    error: s.error.clone(),
                    status: s.status.clone(),
                }
            })
            .collect()
    }

    /// Starts one task per origin: discovery, then polling while it answers.
    /// Does nothing when off.
    pub fn spawn(self: &Arc<Self>, client: reqwest::Client) {
        if self.interval.is_zero() {
            return;
        }
        for index in 0..self.origins.len() {
            tokio::spawn(self.clone().watch(index, client.clone()));
        }
    }

    async fn watch(self: Arc<Self>, index: usize, client: reqwest::Client) {
        let origin = &self.origins[index];
        let mut wait = self.rediscover;
        loop {
            match fetch(&client, &origin.url).await {
                Ok(doc) => {
                    tracing::info!(
                        "upstream status: {} serves {SPEC} (providers: {})",
                        origin.url,
                        origin.providers.join(", ")
                    );
                    origin.record(Ok(doc));
                    let start = tokio::time::Instant::now() + self.interval;
                    let mut ticker = tokio::time::interval_at(start, self.interval);
                    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                    loop {
                        ticker.tick().await;
                        if !origin.record(fetch(&client, &origin.url).await) {
                            break;
                        }
                    }
                    tracing::warn!(
                        "upstream status: {} failed {MAX_FAILED_POLLS} polls in a row; asking again in {}s",
                        origin.url,
                        self.recover.as_secs()
                    );
                    wait = self.recover;
                }
                Err(err) => {
                    tracing::debug!("upstream status: {} doesn't serve {SPEC}: {err}", origin.url);
                    origin.not_supported(err);
                }
            }
            tokio::time::sleep(wait).await;
            wait = (wait * 2).min(self.rediscover);
        }
    }

    /// What the gauges report: each origin's URL, whether it's supported, and
    /// a [`Readout`] of its document if it has one.
    fn readouts(&self) -> Vec<(String, bool, Option<Readout>)> {
        self.origins
            .iter()
            .map(|o| {
                let s = o.state.lock().unwrap();
                (o.url.clone(), s.supported, s.status.as_ref().map(readout))
            })
            .collect()
    }
}

impl Default for UpstreamStatus {
    fn default() -> Self {
        Self::disabled()
    }
}

impl Origin {
    /// Records a fetch of a supported origin. Returns false once it has failed
    /// [`MAX_FAILED_POLLS`] times in a row, when it's no longer supported and
    /// its document is dropped.
    fn record(&self, result: Result<Value, String>) -> bool {
        let mut s = self.state.lock().unwrap();
        match result {
            Ok(doc) => {
                *s = OriginState {
                    supported: true,
                    fetched_ms: Some(now_ms()),
                    error: None,
                    status: Some(doc),
                    failed_polls: 0,
                };
                true
            }
            Err(err) => {
                s.failed_polls += 1;
                s.error = Some(err);
                if s.failed_polls < MAX_FAILED_POLLS {
                    return true;
                }
                s.supported = false;
                s.status = None;
                false
            }
        }
    }

    fn not_supported(&self, err: String) {
        let mut s = self.state.lock().unwrap();
        s.supported = false;
        s.status = None;
        s.failed_polls = 0;
        s.error = Some(err);
    }
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// `GET <origin>/.well-known/llm-upstream-status`, without credentials: the
/// document, or why there isn't one.
async fn fetch(client: &reqwest::Client, origin: &str) -> Result<Value, String> {
    let describe = |err: reqwest::Error| {
        if err.is_timeout() {
            "timed out".to_string()
        } else if err.is_connect() {
            "couldn't connect".to_string()
        } else {
            err.without_url().to_string()
        }
    };
    let mut resp = client
        .get(format!("{origin}{PATH}"))
        .header(reqwest::header::ACCEPT, "application/json")
        .timeout(FETCH_TIMEOUT)
        .send()
        .await
        .map_err(describe)?;
    if resp.status() != reqwest::StatusCode::OK {
        return Err(format!("HTTP {}", resp.status().as_u16()));
    }
    let too_big = || format!("larger than {MAX_DOCUMENT_BYTES} bytes");
    if resp.content_length().is_some_and(|n| n > MAX_DOCUMENT_BYTES as u64) {
        return Err(too_big());
    }
    let mut body = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(describe)? {
        if body.len() + chunk.len() > MAX_DOCUMENT_BYTES {
            return Err(too_big());
        }
        body.extend_from_slice(&chunk);
    }
    parse(&body)
}

/// A status document, if `body` is one this router reads.
fn parse(body: &[u8]) -> Result<Value, String> {
    let doc: Value = serde_json::from_slice(body).map_err(|_| "not JSON".to_string())?;
    if !doc.is_object() {
        return Err("not a JSON object".to_string());
    }
    let Some(spec) = doc.get("spec").and_then(Value::as_str) else {
        return Err("no \"spec\"".to_string());
    };
    let minor = spec.strip_prefix(SPEC).is_some_and(|rest| rest.is_empty() || rest.starts_with('.'));
    if !minor {
        let shown: String = spec.chars().take(60).collect();
        return Err(format!("spec \"{shown}\", not {SPEC}"));
    }
    Ok(doc)
}

/// What the gauges read from one document. A field the document leaves out is
/// `None` (or empty) and isn't reported.
#[derive(Debug, Default, PartialEq)]
struct Readout {
    /// `server.name`, or empty.
    server: String,
    running: Option<u64>,
    waiting: Option<u64>,
    /// How long the job at the front of the wait has waited, by the
    /// upstream's clock; 0 when nothing waits.
    oldest_wait_ms: Option<u64>,
    resident: Vec<String>,
    loading: Option<String>,
    scheduled_loads: Option<u64>,
}

fn readout(doc: &Value) -> Readout {
    let ms = |v: &Value| v.as_u64().or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64));
    let name = |v: &Value| v.as_str().map(|s| s.chars().take(128).collect::<String>());
    let running = doc.pointer("/queue/running").and_then(Value::as_array);
    let waiting = doc.pointer("/queue/waiting").and_then(Value::as_array);
    let time_ms = doc.get("time_ms").and_then(ms);
    let oldest_wait_ms = waiting.zip(time_ms).map(|(jobs, now)| {
        jobs.iter().filter_map(|j| j.get("queued_ms").and_then(ms)).map(|q| now.saturating_sub(q)).max().unwrap_or(0)
    });
    let resident = doc
        .pointer("/models/resident")
        .and_then(Value::as_array)
        .map(|models| models.iter().filter_map(|m| m.get("name").and_then(name)).collect())
        .unwrap_or_default();
    Readout {
        server: doc.pointer("/server/name").and_then(name).unwrap_or_default(),
        running: running.map(|a| a.len() as u64),
        waiting: waiting.map(|a| a.len() as u64),
        oldest_wait_ms,
        resident,
        loading: doc.pointer("/models/loading/name").and_then(name),
        scheduled_loads: doc.pointer("/models/schedule").and_then(Value::as_array).map(|a| a.len() as u64),
    }
}

/// Registers the gauges that report every origin on each metrics export:
/// `router.upstream.status.supported` (1/0, by `origin`), and from supported
/// origins' documents `router.upstream.queue.running`, `.waiting`,
/// `.oldest_wait_ms`, `router.upstream.models.scheduled_loads` (by `origin`
/// and `server`), `router.upstream.models.resident` and `.loading` (1 per
/// model, by `origin`, `server` and `model`). Call once, with the global
/// meter, after the global meter provider is set.
pub fn register_gauges(status: Arc<UpstreamStatus>, meter: &opentelemetry::metrics::Meter) {
    use opentelemetry::KeyValue;
    let attrs = |origin: &str, r: &Readout| {
        vec![KeyValue::new("origin", origin.to_string()), KeyValue::new("server", r.server.clone())]
    };

    let s = status.clone();
    let _ = meter
        .u64_observable_gauge("router.upstream.status.supported")
        .with_description("1 while the origin serves llm-upstream-status, else 0")
        .with_callback(move |obs| {
            for (origin, supported, _) in s.readouts() {
                obs.observe(supported as u64, &[KeyValue::new("origin", origin)]);
            }
        })
        .build();

    type Field = fn(&Readout) -> Option<u64>;
    let counts: [(&'static str, &'static str, Field); 4] = [
        ("router.upstream.queue.running", "Requests the upstream is running", |r| r.running),
        ("router.upstream.queue.waiting", "Requests waiting in the upstream's queue", |r| r.waiting),
        (
            "router.upstream.queue.oldest_wait_ms",
            "How long the oldest waiting request has waited (0: none waiting)",
            |r| r.oldest_wait_ms,
        ),
        ("router.upstream.models.scheduled_loads", "Model loads the upstream's queue will cause", |r| {
            r.scheduled_loads
        }),
    ];
    for (name, description, field) in counts {
        let s = status.clone();
        let _ = meter
            .u64_observable_gauge(name)
            .with_description(description)
            .with_callback(move |obs| {
                for (origin, _, readout) in s.readouts() {
                    if let Some(r) = readout
                        && let Some(v) = field(&r)
                    {
                        obs.observe(v, &attrs(&origin, &r));
                    }
                }
            })
            .build();
    }

    let s = status.clone();
    let _ = meter
        .u64_observable_gauge("router.upstream.models.resident")
        .with_description("1 for each model the upstream has loaded")
        .with_callback(move |obs| {
            for (origin, _, readout) in s.readouts() {
                let Some(r) = readout else { continue };
                for model in &r.resident {
                    let mut a = attrs(&origin, &r);
                    a.push(KeyValue::new("model", model.clone()));
                    obs.observe(1, &a);
                }
            }
        })
        .build();

    let _ = meter
        .u64_observable_gauge("router.upstream.models.loading")
        .with_description("1 while the upstream loads this model")
        .with_callback(move |obs| {
            for (origin, _, readout) in status.readouts() {
                if let Some(r) = readout
                    && let Some(model) = &r.loading
                {
                    let mut a = attrs(&origin, &r);
                    a.push(KeyValue::new("model", model.clone()));
                    obs.observe(1, &a);
                }
            }
        })
        .build();
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router as AxumRouter;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::IntoResponse;
    use axum::routing::get;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// The example document from `docs/upstream-status.md`.
    fn example() -> Value {
        json!({
          "spec": "llm-upstream-status/1",
          "time_ms": 1764770000000u64,
          "server": {"name": "vulcan", "version": "0.1.0"},
          "queue": {
            "concurrency": 1,
            "running": [
              {"id": "q41", "kind": "chat", "endpoint": "/v1/chat/completions", "model": "llama3.2-3b",
               "state": "running", "queued_ms": 1764769999000u64, "started_ms": 1764769999400u64}
            ],
            "waiting": [
              {"id": "q42", "kind": "decision", "endpoint": "/v1/systemone", "model": "gemma-3-it-4b-q4_k_m",
               "state": "waiting", "queued_ms": 1764769999800u64}
            ]
          },
          "models": {
            "resident": [{"name": "llama3.2-3b", "size_bytes": 2306867200u64, "vram_bytes": 2306867200u64, "loaded_ms": 1764700000000u64}],
            "loading": null,
            "available": [{"name": "gemma-3-it-4b-q4_k_m", "size_bytes": 2489757856u64}],
            "schedule": [
              {"model": "gemma-3-it-4b-q4_k_m", "for_request": "q42", "requests_before": 1, "load_ms": 5400}
            ]
          },
          "extensions": {}
        })
    }

    #[test]
    fn origin_drops_a_trailing_v1() {
        assert_eq!(
            origin_of(ProviderFormat::OpenAi, "http://localhost:8080/v1").as_deref(),
            Some("http://localhost:8080")
        );
        assert_eq!(
            origin_of(ProviderFormat::OpenAi, "http://localhost:8080/v1/").as_deref(),
            Some("http://localhost:8080")
        );
        assert_eq!(
            origin_of(ProviderFormat::Ollama, "http://localhost:8080").as_deref(),
            Some("http://localhost:8080")
        );
        assert_eq!(
            origin_of(ProviderFormat::Ollama, "http://localhost:11434/").as_deref(),
            Some("http://localhost:11434")
        );
        assert_eq!(
            origin_of(ProviderFormat::OpenAi, "https://openrouter.ai/api/v1").as_deref(),
            Some("https://openrouter.ai/api")
        );
        assert_eq!(origin_of(ProviderFormat::Anthropic, "https://api.anthropic.com/v1"), None);
        assert_eq!(origin_of(ProviderFormat::Google, "https://generativelanguage.googleapis.com/v1beta"), None);
        assert_eq!(origin_of(ProviderFormat::Comfy, "http://localhost:8188"), None);
    }

    #[test]
    fn providers_on_one_server_share_an_origin() {
        let status = UpstreamStatus::new(
            [
                ("local-llama", ProviderFormat::OpenAi, "http://localhost:8080/v1"),
                ("anthropic", ProviderFormat::Anthropic, "https://api.anthropic.com/v1"),
                ("ollama", ProviderFormat::Ollama, "http://localhost:11434"),
                ("vulcan", ProviderFormat::Ollama, "http://localhost:8080"),
            ],
            2,
        );
        let snap = status.snapshot();
        assert_eq!(snap.len(), 2);
        assert_eq!(snap[0].origin, "http://localhost:8080");
        assert_eq!(snap[0].providers, ["local-llama", "vulcan"]);
        assert_eq!(snap[1].origin, "http://localhost:11434");
        assert!(!snap[0].supported && snap[0].status.is_none());

        let off = UpstreamStatus::new([("vulcan", ProviderFormat::Ollama, "http://localhost:8080")], 0);
        assert!(off.snapshot().is_empty());
    }

    #[test]
    fn parse_accepts_version_1_and_its_minors_only() {
        let doc = |spec: Value| serde_json::to_vec(&json!({"spec": spec, "time_ms": 1})).unwrap();
        assert!(parse(&doc(json!("llm-upstream-status/1"))).is_ok());
        assert!(parse(&doc(json!("llm-upstream-status/1.3"))).is_ok());
        assert!(parse(&doc(json!("llm-upstream-status/10"))).is_err());
        assert!(parse(&doc(json!("llm-upstream-status/2"))).is_err());
        assert!(parse(&doc(json!(1))).is_err());
        assert_eq!(parse(b"{\"time_ms\": 1}").unwrap_err(), "no \"spec\"");
        assert_eq!(parse(b"[1]").unwrap_err(), "not a JSON object");
        assert_eq!(parse(b"<html>").unwrap_err(), "not JSON");
        assert_eq!(parse(&serde_json::to_vec(&example()).unwrap()).unwrap(), example());
    }

    #[test]
    fn readout_of_the_example_document() {
        assert_eq!(
            readout(&example()),
            Readout {
                server: "vulcan".into(),
                running: Some(1),
                waiting: Some(1),
                oldest_wait_ms: Some(200),
                resident: vec!["llama3.2-3b".into()],
                loading: None,
                scheduled_loads: Some(1),
            }
        );
        // Only `spec` and `time_ms` are required.
        assert_eq!(readout(&json!({"spec": SPEC, "time_ms": 5})), Readout::default());
        let loading = json!({"spec": SPEC, "time_ms": 5, "queue": {"waiting": []},
                             "models": {"loading": {"name": "gemma", "since_ms": 1}}});
        let r = readout(&loading);
        assert_eq!((r.waiting, r.oldest_wait_ms, r.loading.as_deref()), (Some(0), Some(0), Some("gemma")));
    }

    /// An upstream whose status document the test sets (`None`: 503), and
    /// how many times it was asked, and whether any request carried
    /// credentials.
    struct FakeUpstream {
        url: String,
        doc: Arc<Mutex<Option<Value>>>,
        hits: Arc<AtomicUsize>,
        saw_auth: Arc<std::sync::atomic::AtomicBool>,
    }

    async fn fake_upstream(doc: Option<Value>) -> FakeUpstream {
        let doc = Arc::new(Mutex::new(doc));
        let hits = Arc::new(AtomicUsize::new(0));
        let saw_auth = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (d, h, a) = (doc.clone(), hits.clone(), saw_auth.clone());
        let app = AxumRouter::new().route(
            PATH,
            get(move |headers: HeaderMap| async move {
                h.fetch_add(1, Ordering::SeqCst);
                if headers.contains_key("authorization") || headers.contains_key("x-api-key") {
                    a.store(true, Ordering::SeqCst);
                }
                match d.lock().unwrap().clone() {
                    Some(doc) => axum::Json(doc).into_response(),
                    None => StatusCode::SERVICE_UNAVAILABLE.into_response(),
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        FakeUpstream { url, doc, hits, saw_auth }
    }

    /// Waits up to 5s for `check` to hold of origin `index`'s snapshot.
    async fn until(status: &UpstreamStatus, index: usize, check: impl Fn(&OriginSnapshot) -> bool) -> OriginSnapshot {
        for _ in 0..500 {
            let snap = status.snapshot().swap_remove(index);
            if check(&snap) {
                return snap;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out; last snapshot: {:?}", status.snapshot()[index]);
    }

    fn fast(status: UpstreamStatus) -> Arc<UpstreamStatus> {
        Arc::new(UpstreamStatus {
            interval: Duration::from_millis(30),
            rediscover: Duration::from_secs(60),
            recover: Duration::from_millis(30),
            ..status
        })
    }

    #[tokio::test]
    async fn discovers_polls_drops_and_recovers_an_origin() {
        let up = fake_upstream(Some(example())).await;
        let none = fake_upstream(None).await;
        // An ollama provider at the root and an openai one at /v1: one origin.
        let v1 = format!("{}/v1", up.url);
        let status = fast(UpstreamStatus::new(
            [
                ("vulcan", ProviderFormat::Ollama, up.url.as_str()),
                ("local-llama", ProviderFormat::OpenAi, v1.as_str()),
                ("plain-ollama", ProviderFormat::Ollama, none.url.as_str()),
            ],
            2,
        ));
        status.spawn(reqwest::Client::new());

        let snap = until(&status, 0, |s| s.supported).await;
        assert_eq!(snap.providers, ["vulcan", "local-llama"]);
        assert_eq!(snap.status.as_ref(), Some(&example()));
        assert!(snap.fetched_ms.is_some() && snap.error.is_none());

        // Polling picks up a new document.
        let mut next = example();
        next["queue"]["waiting"] = json!([]);
        *up.doc.lock().unwrap() = Some(next.clone());
        until(&status, 0, |s| s.status.as_ref() == Some(&next)).await;

        // Three failed polls: no longer supported, the document is dropped.
        *up.doc.lock().unwrap() = None;
        let snap = until(&status, 0, |s| !s.supported).await;
        assert_eq!((snap.status, snap.error.as_deref()), (None, Some("HTTP 503")));

        // It comes back without waiting for the 60s rediscovery round.
        *up.doc.lock().unwrap() = Some(example());
        until(&status, 0, |s| s.supported && s.error.is_none()).await;

        // An origin that never answered was asked once, and stays unsupported.
        let snap = until(&status, 1, |s| s.error.is_some()).await;
        assert!(!snap.supported);
        assert_eq!(snap.error.as_deref(), Some("HTTP 503"));
        assert_eq!(none.hits.load(Ordering::SeqCst), 1);

        assert!(!up.saw_auth.load(Ordering::SeqCst), "status fetches carry no credentials");
    }

    #[test]
    fn gauges_report_supported_origins_documents() {
        use opentelemetry::metrics::MeterProvider as _;
        use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData};
        use opentelemetry_sdk::metrics::{InMemoryMetricExporter, PeriodicReader, SdkMeterProvider};

        let status = Arc::new(UpstreamStatus::new(
            [
                ("vulcan", ProviderFormat::Ollama, "http://localhost:8080"),
                ("plain-ollama", ProviderFormat::Ollama, "http://localhost:11434"),
            ],
            2,
        ));
        let mut doc = example();
        doc["models"]["loading"] = json!({"name": "gemma-3-it-4b-q4_k_m", "since_ms": 1});
        status.origins[0].record(Ok(doc));
        status.origins[1].not_supported("HTTP 404".into());

        let exporter = InMemoryMetricExporter::default();
        let provider =
            SdkMeterProvider::builder().with_reader(PeriodicReader::builder(exporter.clone()).build()).build();
        register_gauges(status, &provider.meter("test"));
        provider.force_flush().unwrap();

        // name -> [(attributes as "k=v" sorted, value)]
        let mut got: std::collections::BTreeMap<String, Vec<(Vec<String>, u64)>> = Default::default();
        for rm in exporter.get_finished_metrics().unwrap() {
            for sm in rm.scope_metrics() {
                for m in sm.metrics() {
                    let AggregatedMetrics::U64(MetricData::Gauge(g)) = m.data() else { panic!("{}", m.name()) };
                    for p in g.data_points() {
                        let mut attrs: Vec<String> =
                            p.attributes().map(|kv| format!("{}={}", kv.key, kv.value)).collect();
                        attrs.sort();
                        got.entry(m.name().to_string()).or_default().push((attrs, p.value()));
                    }
                }
            }
        }
        for points in got.values_mut() {
            points.sort();
        }
        let vulcan = |extra: &[&str]| {
            let mut a: Vec<String> = ["origin=http://localhost:8080", "server=vulcan"].map(String::from).to_vec();
            a.extend(extra.iter().map(|s| s.to_string()));
            a.sort();
            a
        };
        assert_eq!(
            got["router.upstream.status.supported"],
            [
                (vec!["origin=http://localhost:11434".to_string()], 0),
                (vec!["origin=http://localhost:8080".to_string()], 1)
            ]
        );
        assert_eq!(got["router.upstream.queue.running"], [(vulcan(&[]), 1)]);
        assert_eq!(got["router.upstream.queue.waiting"], [(vulcan(&[]), 1)]);
        assert_eq!(got["router.upstream.queue.oldest_wait_ms"], [(vulcan(&[]), 200)]);
        assert_eq!(got["router.upstream.models.scheduled_loads"], [(vulcan(&[]), 1)]);
        assert_eq!(got["router.upstream.models.resident"], [(vulcan(&["model=llama3.2-3b"]), 1)]);
        assert_eq!(got["router.upstream.models.loading"], [(vulcan(&["model=gemma-3-it-4b-q4_k_m"]), 1)]);
    }

    #[tokio::test]
    async fn a_document_with_another_spec_is_not_supported() {
        let up = fake_upstream(Some(json!({"spec": "llm-upstream-status/2", "time_ms": 1}))).await;
        let status = fast(UpstreamStatus::new([("x", ProviderFormat::OpenAi, up.url.as_str())], 2));
        status.spawn(reqwest::Client::new());
        let snap = until(&status, 0, |s| s.error.is_some()).await;
        assert!(!snap.supported && snap.status.is_none());
        assert_eq!(snap.error.as_deref(), Some("spec \"llm-upstream-status/2\", not llm-upstream-status/1"));
    }
}
