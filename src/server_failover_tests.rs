//! Failover, retry and circuit-breaker tests for [`super::dispatch`] and
//! [`super::dispatch_stream`], against mock upstreams that fail in each way
//! a real one can: 5xx, 4xx, refused connections, hangs (before the reply,
//! or before a stream's headers), and under concurrent load.
//!
//! Every test routes with a chain of `prefix ""` rules, so the order
//! upstreams are tried in is fixed: `primary`, then `secondary`, then
//! `tertiary`. A rule whose upstream failover avoids passes through to the
//! next.

use super::*;
use crate::config::Config;

use std::sync::atomic::AtomicUsize;

/// How a mock upstream answers `POST /v1/chat/completions`.
#[derive(Clone, Copy)]
enum Behavior {
    /// 200 with a reply naming the mock (a stream, if asked for one).
    Ok,
    /// That status, with a JSON error body.
    Status(u16),
    /// Never answers.
    Hang,
    /// Fails with 500 on odd-numbered calls (1st, 3rd, ...), else `Ok`.
    Flaky,
}

/// A mock upstream: its base URL and how many requests reached it.
struct Mock {
    url: String,
    calls: Arc<AtomicUsize>,
}

async fn mock(name: &'static str, behavior: Behavior) -> Mock {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let app = AxumRouter::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| {
            let counter = counter.clone();
            async move {
                let n = counter.fetch_add(1, Ordering::SeqCst) + 1;
                let behavior = match behavior {
                    Behavior::Flaky if n % 2 == 1 => Behavior::Status(500),
                    Behavior::Flaky => Behavior::Ok,
                    other => other,
                };
                match behavior {
                    Behavior::Hang => {
                        std::future::pending::<()>().await;
                        unreachable!()
                    }
                    Behavior::Status(code) => (
                        StatusCode::from_u16(code).unwrap(),
                        Json(json!({"error": {"message": format!("{name} says {code}")}})),
                    )
                        .into_response(),
                    Behavior::Ok if body["stream"] == true => {
                        let sse = format!(
                            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                            json!({"id": "c", "object": "chat.completion.chunk", "model": body["model"],
                                   "choices": [{"index": 0, "delta": {"role": "assistant", "content": name}}]}),
                            json!({"id": "c", "object": "chat.completion.chunk", "model": body["model"],
                                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
                        );
                        ([(header::CONTENT_TYPE, "text/event-stream")], sse).into_response()
                    }
                    Behavior::Ok | Behavior::Flaky => Json(json!({
                        "id": "c", "object": "chat.completion", "model": body["model"],
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": name},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }))
                    .into_response(),
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Mock { url, calls }
}

/// A base URL nothing listens on: connecting is refused.
async fn refused() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    url
}

struct Setup {
    /// `(name, base URL)`, tried in this order.
    upstreams: Vec<(&'static str, String)>,
    failover_attempts: u32,
    request_timeout: Option<Duration>,
    /// Extra TOML, e.g. a `[health]` table.
    extra: &'static str,
}

impl Setup {
    fn new(upstreams: Vec<(&'static str, String)>) -> Self {
        Setup { upstreams, failover_attempts: 2, request_timeout: None, extra: "" }
    }
}

/// The router under test: its URL and its in-flight counter.
struct Router {
    url: String,
    in_flight: Arc<AtomicU64>,
    client: reqwest::Client,
}

async fn router(setup: Setup) -> Router {
    let mut toml_config = String::from(setup.extra);
    for (name, url) in &setup.upstreams {
        toml_config
            .push_str(&format!("\n[[providers]]\nname = \"{name}\"\nformat = \"openai\"\nbase_url = \"{url}/v1\"\n"));
    }
    for (name, _) in &setup.upstreams {
        toml_config
            .push_str(&format!("\n[[routers]]\ntype = \"prefix\"\nmodel_prefix = \"\"\nprovider = \"{name}\"\n"));
    }
    let config: Config = toml::from_str(&toml_config).unwrap();
    let (events, _) = broadcast::channel(1024);
    let in_flight = Arc::new(AtomicU64::new(0));
    let state = AppState {
        router: Arc::new(ModelRouter::from_config(&config).unwrap()),
        client: reqwest::Client::new(),
        logger: None,
        plugins: Arc::new(PluginRegistry::from_config(&config)),
        classifiers: Arc::new(ClassifierRegistry::from_config(&config).unwrap()),
        response_classifiers: Arc::new(ResponseClassifierRegistry::from_config(&config)),
        events,
        in_flight: in_flight.clone(),
        next_id: Arc::new(AtomicU64::new(0)),
        auth: Arc::new(crate::auth::Auth::none()),
        allowed_hosts: Vec::new(),
        spend: Arc::new(crate::spend::KeySpend::in_memory()),
        rate_limits: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
        request_timeout: setup.request_timeout,
        failover_attempts: setup.failover_attempts,
        decisions: None,
        compliance: Arc::default(),
        upstream_status: Arc::default(),
        stats: Arc::default(),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = build_app(state, false);
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Router { url, in_flight, client: reqwest::Client::new() }
}

impl Router {
    async fn chat(&self, stream: bool) -> reqwest::Response {
        self.chat_with(stream, &[]).await
    }

    async fn chat_with(&self, stream: bool, headers: &[(&str, &str)]) -> reqwest::Response {
        let mut rb = self
            .client
            .post(format!("{}/v1/chat/completions", self.url))
            .json(&json!({"model": "m", "stream": stream, "messages": [{"role": "user", "content": "hi"}]}));
        for (name, value) in headers {
            rb = rb.header(*name, *value);
        }
        rb.send().await.unwrap()
    }

    async fn health(&self) -> Value {
        self.client.get(format!("{}/health/upstreams", self.url)).send().await.unwrap().json().await.unwrap()
    }

    /// The health entry for `(provider, model)`.
    async fn upstream(&self, provider: &str, model: &str) -> Value {
        let health = self.health().await;
        health["upstreams"]
            .as_array()
            .unwrap()
            .iter()
            .find(|u| u["provider"] == provider && u["model"] == model)
            .cloned()
            .unwrap_or(Value::Null)
    }

    /// Waits for every request (streams included) to finish.
    async fn settled(&self) {
        for _ in 0..200 {
            if self.in_flight.load(Ordering::SeqCst) == 0 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("in_flight stuck at {}", self.in_flight.load(Ordering::SeqCst));
    }
}

/// Who answered a streamed reply: the content of its chunks.
async fn streamed_text(resp: reqwest::Response) -> String {
    let body = resp.text().await.unwrap();
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect()
}

async fn reply_text(resp: reqwest::Response) -> String {
    let body: Value = resp.json().await.unwrap();
    body["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string()
}

#[tokio::test]
async fn a_5xx_fails_over_to_the_next_upstream() {
    let primary = mock("primary", Behavior::Status(503)).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])).await;

    let resp = r.chat(false).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-router-provider"], "secondary");
    assert_eq!(reply_text(resp).await, "secondary");
    assert_eq!(primary.calls.load(Ordering::SeqCst), 1);
    assert_eq!(r.upstream("primary", "m").await["consecutive_failures"], 1);
    r.settled().await;
}

#[tokio::test]
async fn a_refused_connection_avoids_the_whole_provider() {
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup::new(vec![("primary", refused().await), ("secondary", secondary.url.clone())])).await;

    let resp = r.chat(false).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-router-provider"], "secondary");
    // A connection failure ejects the provider at once, not just the model.
    let wide = r.upstream("primary", crate::health::PROVIDER_WIDE).await;
    assert_eq!(wide["state"], "ejected");
    assert_eq!(wide["reason"], "unreachable");
    r.settled().await;
}

#[tokio::test]
async fn a_client_error_is_not_failed_over_and_keeps_its_status() {
    let primary = mock("primary", Behavior::Status(400)).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])).await;

    let resp = r.chat(false).await;
    // The request was bad: another upstream won't take it either, and the
    // client must see a 400 (which SDKs don't retry), not a 502 (which they do).
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(resp.text().await.unwrap().contains("primary says 400"));
    assert_eq!(secondary.calls.load(Ordering::SeqCst), 0);
    assert_eq!(r.upstream("primary", "m").await["consecutive_failures"], 0, "a 400 isn't the upstream's fault");
    r.settled().await;
}

#[tokio::test]
async fn when_every_upstream_fails_the_client_gets_the_last_upstream_error() {
    let primary = mock("primary", Behavior::Status(500)).await;
    let secondary = mock("secondary", Behavior::Status(502)).await;
    let r = router(Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])).await;

    let resp = r.chat(false).await;
    // Not a 400 "no provider configured": every upstream was tried and
    // failed, so the client gets the last one's reply (here a 502, which
    // clients retry), saying why.
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    let body = resp.text().await.unwrap();
    assert!(body.contains("secondary says 502"), "{body}");
    assert_eq!(primary.calls.load(Ordering::SeqCst), 1);
    assert_eq!(secondary.calls.load(Ordering::SeqCst), 1);

    let resp = r.chat(true).await;
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    assert!(resp.text().await.unwrap().contains("secondary says 502"));
    r.settled().await;
}

#[tokio::test]
async fn failover_attempts_cap_the_upstreams_tried() {
    let primary = mock("primary", Behavior::Status(500)).await;
    let secondary = mock("secondary", Behavior::Status(500)).await;
    let tertiary = mock("tertiary", Behavior::Ok).await;
    let upstreams = vec![
        ("primary", primary.url.clone()),
        ("secondary", secondary.url.clone()),
        ("tertiary", tertiary.url.clone()),
    ];

    // One extra try: primary, then secondary, then give up.
    let r = router(Setup { failover_attempts: 1, ..Setup::new(upstreams.clone()) }).await;
    let resp = r.chat(false).await;
    assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR, "the last upstream's own status");
    assert_eq!(tertiary.calls.load(Ordering::SeqCst), 0);

    // Zero fails fast.
    let r = router(Setup { failover_attempts: 0, ..Setup::new(upstreams.clone()) }).await;
    assert_eq!(r.chat(false).await.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(secondary.calls.load(Ordering::SeqCst), 1, "only the first router's call reached secondary");

    // Two reaches tertiary.
    let r = router(Setup::new(upstreams)).await;
    let resp = r.chat(false).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-router-provider"], "tertiary");
}

#[tokio::test]
async fn a_forced_provider_is_never_failed_over() {
    let primary = mock("primary", Behavior::Status(503)).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])).await;

    // The upstream's own status comes through.
    let resp = r.chat_with(false, &[("x-router-provider", "primary")]).await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let resp = r.chat_with(true, &[("x-router-provider", "primary")]).await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(secondary.calls.load(Ordering::SeqCst), 0);
    r.settled().await;
}

#[tokio::test]
async fn a_hung_upstream_times_out_and_fails_over() {
    let primary = mock("primary", Behavior::Hang).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup {
        request_timeout: Some(Duration::from_millis(300)),
        ..Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])
    })
    .await;

    let started = Instant::now();
    let resp = r.chat(false).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-router-provider"], "secondary");
    assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
    r.settled().await;
}

#[tokio::test]
async fn a_stream_that_never_opens_times_out_and_fails_over() {
    let primary = mock("primary", Behavior::Hang).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup {
        request_timeout: Some(Duration::from_millis(300)),
        ..Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])
    })
    .await;

    // Without a deadline on opening the stream, this waits out the HTTP
    // client's 10-minute read timeout.
    let resp = tokio::time::timeout(Duration::from_secs(5), r.chat(true)).await.expect("the stream never opened");
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-router-provider"], "secondary");
    assert_eq!(streamed_text(resp).await, "secondary");
    assert_eq!(primary.calls.load(Ordering::SeqCst), 1);
    r.settled().await;
}

#[tokio::test]
async fn a_stream_fails_over_before_its_first_byte() {
    let primary = mock("primary", Behavior::Status(529)).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])).await;

    let resp = r.chat(true).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["x-router-provider"], "secondary");
    assert_eq!(streamed_text(resp).await, "secondary");
    r.settled().await;
}

#[tokio::test]
async fn a_failing_upstream_is_ejected_after_the_threshold_and_tried_again_after_cooldown() {
    let primary = mock("primary", Behavior::Status(500)).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = router(Setup {
        extra: "[health]\nfailure_threshold = 3\nbase_cooldown_secs = 1\n",
        ..Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])
    })
    .await;

    for _ in 0..10 {
        assert_eq!(r.chat(false).await.status(), StatusCode::OK);
    }
    // Three failures in a row eject it; after that it isn't called at all.
    assert_eq!(primary.calls.load(Ordering::SeqCst), 3);
    let entry = r.upstream("primary", "m").await;
    assert_eq!(entry["state"], "ejected");
    assert_eq!(entry["reason"], "errors");

    // After the cooldown, one request is its trial. It fails: ejected again,
    // and the cooldown doubles.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    assert_eq!(r.chat(false).await.status(), StatusCode::OK);
    assert_eq!(primary.calls.load(Ordering::SeqCst), 4);
    let entry = r.upstream("primary", "m").await;
    assert_eq!(entry["state"], "ejected");
    assert_eq!(entry["ejections"], 2);
    r.settled().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_load_with_a_flaky_upstream_always_succeeds() {
    let primary = mock("primary", Behavior::Flaky).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = Arc::new(
        router(Setup {
            // Never eject: every other primary call fails, so it's never
            // `failure_threshold` in a row.
            extra: "[health]\nfailure_threshold = 1000\n",
            ..Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])
        })
        .await,
    );

    let tasks: Vec<_> = (0..400)
        .map(|i| {
            let r = r.clone();
            tokio::spawn(async move {
                let stream = i % 2 == 0;
                let resp = r.chat(stream).await;
                assert_eq!(resp.status(), StatusCode::OK, "request {i}");
                let provider = resp.headers()["x-router-provider"].to_str().unwrap().to_string();
                let text = if stream { streamed_text(resp).await } else { reply_text(resp).await };
                assert_eq!(text, provider, "request {i} was answered by its X-Router-Provider");
                provider
            })
        })
        .collect();
    let mut by_secondary = 0;
    for task in tasks {
        if task.await.unwrap() == "secondary" {
            by_secondary += 1;
        }
    }
    r.settled().await;

    // Every primary failure was failed over to secondary exactly once.
    let primary_calls = primary.calls.load(Ordering::SeqCst);
    assert_eq!(primary_calls, 400, "every request tried primary first");
    assert_eq!(by_secondary, primary_calls.div_ceil(2));
    assert_eq!(secondary.calls.load(Ordering::SeqCst), by_secondary);
    let entry = r.upstream("primary", "m").await;
    assert_eq!(entry["requests"], 400);
    assert_eq!(entry["failures"], 200);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_load_on_a_dead_upstream_ejects_it_and_never_fails_a_request() {
    let primary = mock("primary", Behavior::Status(500)).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = Arc::new(
        router(Setup {
            extra: "[health]\nfailure_threshold = 3\nbase_cooldown_secs = 60\n",
            ..Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])
        })
        .await,
    );

    // A burst, then more once primary is ejected.
    for wave in 0..2 {
        let tasks: Vec<_> = (0..200)
            .map(|i| {
                let r = r.clone();
                tokio::spawn(async move {
                    let resp = r.chat(i % 2 == 0).await;
                    assert_eq!(resp.status(), StatusCode::OK, "wave {wave} request {i}");
                    resp.text().await.unwrap();
                })
            })
            .collect();
        for task in tasks {
            task.await.unwrap();
        }
        if wave == 0 {
            assert_eq!(r.upstream("primary", "m").await["state"], "ejected");
        }
    }
    r.settled().await;

    // Requests in flight while it was being ejected may have reached it;
    // none sent after did.
    let after_first_wave = primary.calls.load(Ordering::SeqCst);
    assert!(after_first_wave >= 3);
    assert!(after_first_wave <= 200);
    assert_eq!(r.upstream("primary", "m").await["ejections"], 1, "concurrent failures eject once");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn a_half_open_upstream_gets_a_single_trial_under_concurrent_load() {
    let primary = mock("primary", Behavior::Hang).await;
    let secondary = mock("secondary", Behavior::Ok).await;
    let r = Arc::new(
        router(Setup {
            request_timeout: Some(Duration::from_millis(500)),
            extra: "[health]\nfailure_threshold = 1\nbase_cooldown_secs = 1\n",
            ..Setup::new(vec![("primary", primary.url.clone()), ("secondary", secondary.url.clone())])
        })
        .await,
    );

    // One timeout ejects it.
    assert_eq!(r.chat(false).await.status(), StatusCode::OK);
    assert_eq!(primary.calls.load(Ordering::SeqCst), 1);

    // Cooldown over, a burst arrives: only one request may be the trial;
    // the rest go straight to secondary rather than all hanging on primary.
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let tasks: Vec<_> = (0..100)
        .map(|i| {
            let r = r.clone();
            tokio::spawn(async move {
                let resp = r.chat(i % 2 == 0).await;
                assert_eq!(resp.status(), StatusCode::OK);
                resp.text().await.unwrap();
            })
        })
        .collect();
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(primary.calls.load(Ordering::SeqCst), 2, "the half-open upstream got more than one trial");
    r.settled().await;
}
