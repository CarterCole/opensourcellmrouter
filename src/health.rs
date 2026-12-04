//! Upstream health: a circuit breaker per upstream, fed by real traffic and
//! by token-free active probes, consulted by the router so traffic only goes
//! where it can be served. Configured by [`HealthConfig`] (`[health]`).
//!
//! An *upstream* is a `(provider, model)` pair. Each provider also has a
//! provider-wide entry (model [`PROVIDER_WIDE`]) for failures that aren't
//! about one model: connection errors, a rejected key (401), failed probes.
//! A pair is routable only when both its own entry and its provider's are.
//!
//! ```text
//!   healthy ──(failure_threshold failures in a row, or one 403/404/410)──▶ ejected
//!      ▲                                                                      │
//!      └──── trial request succeeds ◀── half-open (one trial) ◀── cooldown ───┘
//!                                        trial fails: ejected again, cooldown ×2
//! ```
//!
//! Upstream 400/413/422 replies are the request's fault, not the upstream's,
//! and leave health alone (see [`FailureKind::Client`]).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

use crate::config::HealthConfig;
use crate::provider::ProviderHttpError;

/// The model name of a provider's provider-wide entry.
pub const PROVIDER_WIDE: &str = "*";

/// A half-open upstream's trial request is assumed lost after this long, and
/// another request may try.
const TRIAL_TIMEOUT: Duration = Duration::from_secs(120);

/// Smoothing for the latency and success averages: each new sample counts this
/// much.
const EWMA_ALPHA: f64 = 0.2;

/// What an upstream failure says about the upstream, from
/// [`classify_failure`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FailureKind {
    /// Overloaded, 5xx, timed out: counts toward `failure_threshold`.
    Transient,
    /// 429: not unhealthy, just busy. The provider's rate limiter holds it
    /// off for as long as it asked (see [`crate::ratelimit`]); no ejection.
    RateLimited,
    /// 403/404/410: this model won't work here until something changes.
    /// Ejects the pair for `max_cooldown_secs` at once.
    Permanent,
    /// The provider itself: connection failure (ejects with backoff) or a
    /// rejected key (401, ejects for `max_cooldown_secs`).
    Provider { auth: bool },
    /// 400/413/422: the request was bad. No health effect and no failover.
    Client,
}

impl FailureKind {
    /// Whether retrying on another upstream could help.
    pub fn should_fail_over(self) -> bool {
        self != FailureKind::Client
    }

    /// Whether failover should avoid the whole provider, not just this model.
    pub fn whole_provider(self) -> bool {
        matches!(self, FailureKind::Provider { .. })
    }

    fn reason(self) -> &'static str {
        match self {
            FailureKind::Transient => "errors",
            FailureKind::RateLimited => "rate_limited",
            FailureKind::Permanent => "unavailable",
            FailureKind::Provider { auth: true } => "auth",
            FailureKind::Provider { auth: false } => "unreachable",
            FailureKind::Client => "client",
        }
    }
}

/// Reads an upstream error: an HTTP reply from the provider
/// ([`ProviderHttpError`]) by its status, a transport error by whether it
/// could connect at all. Anything else (a timeout, a body that didn't parse)
/// is [`FailureKind::Transient`].
pub fn classify_failure(err: &anyhow::Error) -> FailureKind {
    for cause in err.chain() {
        if let Some(http) = cause.downcast_ref::<ProviderHttpError>() {
            return match http.status {
                400 | 413 | 422 => FailureKind::Client,
                401 => FailureKind::Provider { auth: true },
                403 | 404 | 410 => FailureKind::Permanent,
                429 => FailureKind::RateLimited,
                _ => FailureKind::Transient,
            };
        }
        if let Some(req) = cause.downcast_ref::<reqwest::Error>()
            && req.is_connect()
        {
            return FailureKind::Provider { auth: false };
        }
    }
    FailureKind::Transient
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Healthy,
    /// Cooldown over; the next request is a trial.
    HalfOpen,
    Ejected,
}

#[derive(Debug, Default)]
struct Entry {
    consecutive_failures: u32,
    open_until: Option<Instant>,
    /// The last cooldown used; the next ejection doubles it. Zero once healthy.
    cooldown: Duration,
    reason: Option<&'static str>,
    trial_started: Option<Instant>,
    last_error: Option<String>,
    last_change_ms: u64,
    ejections: u64,
    requests: u64,
    failures: u64,
    latency_ewma_ms: Option<f64>,
    success_ewma: Option<f64>,
    /// Averages of streamed replies' speed (see [`crate::speed`]).
    ttft_ewma_ms: Option<f64>,
    tokens_per_sec_ewma: Option<f64>,
}

impl Entry {
    fn state(&self, now: Instant) -> State {
        match self.open_until {
            None => State::Healthy,
            Some(until) if now < until => State::Ejected,
            Some(_) => State::HalfOpen,
        }
    }

    fn routable(&self, now: Instant) -> bool {
        match self.state(now) {
            State::Healthy => true,
            State::Ejected => false,
            State::HalfOpen => self.trial_started.is_none_or(|t| now.duration_since(t) > TRIAL_TIMEOUT),
        }
    }

    fn close(&mut self) {
        if self.open_until.is_some() {
            self.last_change_ms = now_ms();
        }
        self.consecutive_failures = 0;
        self.open_until = None;
        self.cooldown = Duration::ZERO;
        self.reason = None;
        self.trial_started = None;
    }

    fn sample(&mut self, success: bool, latency: Option<Duration>) {
        self.requests += 1;
        if !success {
            self.failures += 1;
        }
        let s = if success { 1.0 } else { 0.0 };
        self.success_ewma = Some(self.success_ewma.map_or(s, |e| e + EWMA_ALPHA * (s - e)));
        if let Some(latency) = latency {
            let ms = latency.as_secs_f64() * 1000.0;
            self.latency_ewma_ms = Some(ewma(self.latency_ewma_ms, ms));
        }
    }
}

fn ewma(average: Option<f64>, sample: f64) -> f64 {
    average.map_or(sample, |e| e + EWMA_ALPHA * (sample - e))
}

/// One upstream's health, for `GET /health/upstreams` and the metrics.
#[derive(Debug, Clone, Serialize)]
pub struct UpstreamStatus {
    pub provider: String,
    /// [`PROVIDER_WIDE`] for the provider-wide entry.
    pub model: String,
    pub state: State,
    /// Why it's ejected (`errors`, `unavailable`, `auth`, `unreachable`,
    /// `probe`), if it is.
    pub reason: Option<&'static str>,
    pub consecutive_failures: u32,
    pub ejections: u64,
    /// Seconds until a half-open trial, while ejected.
    pub retry_in_secs: Option<u64>,
    pub requests: u64,
    pub failures: u64,
    /// For a stream, the time to open it (headers back), not to its first
    /// token: that's `ttft_ewma_ms`.
    pub latency_ewma_ms: Option<f64>,
    /// Average time from sending a streamed request to its first token.
    pub ttft_ewma_ms: Option<f64>,
    /// Average output tokens per second of streamed replies.
    pub tokens_per_sec_ewma: Option<f64>,
    pub success_rate: Option<f64>,
    pub last_error: Option<String>,
    /// When the state last changed (Unix ms), if it ever has.
    pub last_change_ms: Option<u64>,
}

pub struct HealthRegistry {
    config: HealthConfig,
    entries: Mutex<BTreeMap<(String, String), Entry>>,
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn key(provider: &str, model: &str) -> (String, String) {
    (provider.to_string(), model.to_string())
}

impl HealthRegistry {
    pub fn new(config: HealthConfig) -> Self {
        HealthRegistry { config, entries: Mutex::new(BTreeMap::new()) }
    }

    pub fn config(&self) -> &HealthConfig {
        &self.config
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<(String, String), Entry>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts tracking `(provider, model)` (and its provider-wide entry) as
    /// healthy, so it's reported before any traffic reaches it.
    pub fn track(&self, provider: &str, model: &str) {
        let mut entries = self.lock();
        entries.entry(key(provider, PROVIDER_WIDE)).or_default();
        entries.entry(key(provider, model)).or_default();
    }

    /// Whether routing may pick `(provider, model)`: neither it nor its
    /// provider is ejected, and neither is a half-open upstream whose trial
    /// is already under way. Always true with `enabled = false`.
    pub fn available(&self, provider: &str, model: &str) -> bool {
        if !self.config.enabled {
            return true;
        }
        let now = Instant::now();
        let entries = self.lock();
        [PROVIDER_WIDE, model].iter().all(|m| entries.get(&key(provider, m)).is_none_or(|e| e.routable(now)))
    }

    /// Call when a request is about to go to `(provider, model)`: claims a
    /// half-open upstream's single trial.
    pub fn begin_attempt(&self, provider: &str, model: &str) {
        let now = Instant::now();
        let mut entries = self.lock();
        for m in [PROVIDER_WIDE, model] {
            let entry = entries.entry(key(provider, m)).or_default();
            if entry.state(now) == State::HalfOpen && entry.trial_started.is_none() {
                entry.trial_started = Some(now);
            }
        }
    }

    pub fn record_success(&self, provider: &str, model: &str, latency: Duration) {
        let mut entries = self.lock();
        for m in [PROVIDER_WIDE, model] {
            let entry = entries.entry(key(provider, m)).or_default();
            if entry.open_until.is_some() {
                tracing::info!("upstream {provider}/{m} recovered");
            }
            entry.close();
            if m != PROVIDER_WIDE {
                entry.sample(true, Some(latency));
            }
        }
    }

    /// Folds a streamed reply's speed into `(provider, model)`'s averages.
    pub fn record_speed(&self, provider: &str, model: &str, speed: crate::speed::Speed) {
        if speed == crate::speed::Speed::default() {
            return;
        }
        let mut entries = self.lock();
        let entry = entries.entry(key(provider, model)).or_default();
        if let Some(ms) = speed.ttft_ms {
            entry.ttft_ewma_ms = Some(ewma(entry.ttft_ewma_ms, ms as f64));
        }
        if let Some(rate) = speed.tokens_per_sec {
            entry.tokens_per_sec_ewma = Some(ewma(entry.tokens_per_sec_ewma, rate));
        }
    }

    /// Records a failed request to `(provider, model)` and ejects whatever
    /// `kind` says is at fault. Returns `kind` for the caller's failover
    /// decision.
    pub fn record_failure(&self, provider: &str, model: &str, kind: FailureKind, error: &str) -> FailureKind {
        if kind == FailureKind::Client {
            return kind;
        }
        if kind == FailureKind::RateLimited {
            let mut entries = self.lock();
            let entry = entries.entry(key(provider, model)).or_default();
            entry.sample(false, None);
            entry.last_error = Some(truncate(error));
            return kind;
        }
        let now = Instant::now();
        let base = Duration::from_secs(self.config.base_cooldown_secs);
        let max = Duration::from_secs(self.config.max_cooldown_secs);
        let mut entries = self.lock();

        let model_entry = entries.entry(key(provider, model)).or_default();
        model_entry.sample(false, None);
        model_entry.last_error = Some(truncate(error));

        let (target, cooldown) = match kind {
            FailureKind::Permanent => (model, Some(max)),
            FailureKind::Provider { auth: true } => (PROVIDER_WIDE, Some(max)),
            FailureKind::Provider { auth: false } => (PROVIDER_WIDE, None),
            FailureKind::Transient | FailureKind::Client | FailureKind::RateLimited => (model, None),
        };
        let entry = entries.entry(key(provider, target)).or_default();
        entry.last_error = Some(truncate(error));
        entry.consecutive_failures += 1;
        let was_trial = entry.state(now) == State::HalfOpen;
        let eject = cooldown.is_some()
            || was_trial
            || matches!(kind, FailureKind::Provider { .. })
            || entry.consecutive_failures >= self.config.failure_threshold.max(1);
        if eject && entry.state(now) != State::Ejected {
            let cooldown =
                cooldown.unwrap_or_else(|| if entry.cooldown.is_zero() { base } else { (entry.cooldown * 2).min(max) });
            entry.cooldown = cooldown;
            entry.open_until = Some(now + cooldown);
            entry.trial_started = None;
            entry.reason = Some(kind.reason());
            entry.ejections += 1;
            entry.last_change_ms = now_ms();
            tracing::warn!(
                "ejecting upstream {provider}/{target} for {}s ({}): {}",
                cooldown.as_secs(),
                kind.reason(),
                truncate(error)
            );
            record_ejection(provider, target, kind.reason());
        }
        kind
    }

    /// Records an active probe of `provider`: `Ok` if it answered (anything
    /// but a 5xx), `Err` with why not. A failed probe ejects the provider; a
    /// good one restores it if a probe or connection failure ejected it.
    pub fn record_probe(&self, provider: &str, result: Result<(), String>) {
        let now = Instant::now();
        let mut entries = self.lock();
        let entry = entries.entry(key(provider, PROVIDER_WIDE)).or_default();
        match result {
            Ok(()) => {
                if matches!(entry.reason, Some("probe" | "unreachable")) {
                    tracing::info!("probe: provider '{provider}' is reachable again");
                    entry.close();
                }
            }
            Err(error) => {
                entry.last_error = Some(truncate(&error));
                // Until the next probe, at least; a good probe restores it sooner.
                let cooldown = Duration::from_secs(self.config.probe_interval_secs.max(self.config.base_cooldown_secs));
                if entry.reason == Some("probe") && entry.open_until.is_some() {
                    // Still down: keep it out, without a new ejection.
                    entry.open_until = Some(now + cooldown);
                    entry.trial_started = None;
                } else if entry.state(now) != State::Ejected {
                    entry.open_until = Some(now + cooldown);
                    entry.cooldown = cooldown;
                    entry.trial_started = None;
                    entry.reason = Some("probe");
                    entry.ejections += 1;
                    entry.last_change_ms = now_ms();
                    tracing::warn!("probe: ejecting provider '{provider}': {error}");
                    record_ejection(provider, PROVIDER_WIDE, "probe");
                }
            }
        }
    }

    /// Average latency of `(provider, model)`'s successful requests, once it
    /// has had one.
    pub fn latency_ms(&self, provider: &str, model: &str) -> Option<f64> {
        self.lock().get(&key(provider, model)).and_then(|e| e.latency_ewma_ms)
    }

    /// Weight for a weighted-random pick: recent success rate (floored at
    /// 0.05, so a recovering upstream still gets some traffic) over the
    /// square root of average latency in seconds (floored at 0.2 s). Untried
    /// upstreams count as fully successful at 1 s.
    pub fn weight(&self, provider: &str, model: &str) -> f64 {
        let entries = self.lock();
        let entry = entries.get(&key(provider, model));
        let success = entry.and_then(|e| e.success_ewma).unwrap_or(1.0).max(0.05);
        let latency_s = entry.and_then(|e| e.latency_ewma_ms).map_or(1.0, |ms| ms / 1000.0).max(0.2);
        success / latency_s.sqrt()
    }

    pub fn snapshot(&self) -> Vec<UpstreamStatus> {
        let now = Instant::now();
        self.lock()
            .iter()
            .map(|((provider, model), e)| {
                let state = e.state(now);
                UpstreamStatus {
                    provider: provider.clone(),
                    model: model.clone(),
                    state,
                    reason: e.reason,
                    consecutive_failures: e.consecutive_failures,
                    ejections: e.ejections,
                    retry_in_secs: e.open_until.filter(|u| *u > now).map(|u| (u - now).as_secs()),
                    requests: e.requests,
                    failures: e.failures,
                    latency_ewma_ms: e.latency_ewma_ms,
                    ttft_ewma_ms: e.ttft_ewma_ms,
                    tokens_per_sec_ewma: e.tokens_per_sec_ewma,
                    success_rate: e.success_ewma,
                    last_error: e.last_error.clone(),
                    last_change_ms: (e.last_change_ms > 0).then_some(e.last_change_ms),
                }
            })
            .collect()
    }
}

fn truncate(s: &str) -> String {
    let mut out: String = s.chars().take(300).collect();
    if out.len() < s.len() {
        out.push('…');
    }
    out
}

fn record_ejection(provider: &str, model: &str, reason: &'static str) {
    opentelemetry::global::meter("opensourcellmrouter").u64_counter("router.upstream.ejections").build().add(
        1,
        &[
            opentelemetry::KeyValue::new("provider", provider.to_string()),
            opentelemetry::KeyValue::new("model", model.to_string()),
            opentelemetry::KeyValue::new("reason", reason),
        ],
    );
}

/// Registers the observable gauges that report `registry` on each metrics
/// export: `router.upstream.healthy` (1 healthy, 0.5 half-open, 0 ejected)
/// and `router.upstream.latency_ms` (average latency), both by `provider` and
/// `model`, plus `router.upstream.ttft_ms` and `router.upstream.tokens_per_sec`
/// (averages of streamed replies). Call once, after the global meter provider
/// is set.
pub fn register_gauges(registry: std::sync::Arc<HealthRegistry>) {
    use opentelemetry::KeyValue;
    let meter = opentelemetry::global::meter("opensourcellmrouter");
    let r = registry.clone();
    let _ = meter
        .f64_observable_gauge("router.upstream.healthy")
        .with_description("1 = healthy, 0.5 = half-open (next request is a trial), 0 = ejected")
        .with_callback(move |obs| {
            for s in r.snapshot() {
                let v = match s.state {
                    State::Healthy => 1.0,
                    State::HalfOpen => 0.5,
                    State::Ejected => 0.0,
                };
                obs.observe(v, &[KeyValue::new("provider", s.provider), KeyValue::new("model", s.model)]);
            }
        })
        .build();
    let r = registry.clone();
    let _ = meter
        .f64_observable_gauge("router.upstream.latency_ms")
        .with_description("Average latency of successful requests (EWMA)")
        .with_callback(move |obs| {
            for s in r.snapshot() {
                if let Some(ms) = s.latency_ewma_ms {
                    obs.observe(ms, &[KeyValue::new("provider", s.provider), KeyValue::new("model", s.model)]);
                }
            }
        })
        .build();
    let r = registry.clone();
    let _ = meter
        .f64_observable_gauge("router.upstream.ttft_ms")
        .with_description("Average time from sending a streamed request to its first token (EWMA)")
        .with_callback(move |obs| {
            for s in r.snapshot() {
                if let Some(ms) = s.ttft_ewma_ms {
                    obs.observe(ms, &[KeyValue::new("provider", s.provider), KeyValue::new("model", s.model)]);
                }
            }
        })
        .build();
    let _ = meter
        .f64_observable_gauge("router.upstream.tokens_per_sec")
        .with_description("Average output tokens per second of streamed replies (EWMA)")
        .with_callback(move |obs| {
            for s in registry.snapshot() {
                if let Some(rate) = s.tokens_per_sec_ewma {
                    obs.observe(rate, &[KeyValue::new("provider", s.provider), KeyValue::new("model", s.model)]);
                }
            }
        })
        .build();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry(threshold: u32) -> HealthRegistry {
        HealthRegistry::new(HealthConfig {
            enabled: true,
            failure_threshold: threshold,
            base_cooldown_secs: 30,
            max_cooldown_secs: 600,
            probe_interval_secs: 0,
            probe_timeout_secs: 5,
        })
    }

    fn http(status: u16) -> anyhow::Error {
        ProviderHttpError { provider: "p".into(), status, body: "x".into() }.into()
    }

    #[test]
    fn classifies_upstream_errors() {
        assert_eq!(classify_failure(&http(400)), FailureKind::Client);
        assert_eq!(classify_failure(&http(401)), FailureKind::Provider { auth: true });
        assert_eq!(classify_failure(&http(410)), FailureKind::Permanent);
        assert_eq!(classify_failure(&http(403)), FailureKind::Permanent);
        assert_eq!(classify_failure(&http(429)), FailureKind::RateLimited);
        assert_eq!(classify_failure(&http(503)), FailureKind::Transient);
        assert_eq!(classify_failure(&http(524)), FailureKind::Transient);
        assert_eq!(classify_failure(&anyhow::anyhow!("timed out")), FailureKind::Transient);
        // Wrapped in context, as provider.rs does.
        assert_eq!(classify_failure(&http(410).context("calling provider 'p'")), FailureKind::Permanent);
        assert!(!FailureKind::Client.should_fail_over());
        assert!(FailureKind::Provider { auth: false }.whole_provider());
    }

    #[test]
    fn ejects_after_threshold_and_recovers_through_a_trial() {
        let h = registry(3);
        for _ in 0..2 {
            h.record_failure("p", "m", FailureKind::Transient, "503");
        }
        assert!(h.available("p", "m"));
        h.record_failure("p", "m", FailureKind::Transient, "503");
        assert!(!h.available("p", "m"));
        assert!(h.available("p", "other"), "only that model is ejected");

        // Pretend the cooldown passed: half-open, one trial at a time.
        h.lock().get_mut(&key("p", "m")).unwrap().open_until = Some(Instant::now());
        assert!(h.available("p", "m"));
        h.begin_attempt("p", "m");
        assert!(!h.available("p", "m"), "the trial is taken");

        // Trial fails: ejected again with double the cooldown.
        h.record_failure("p", "m", FailureKind::Transient, "503");
        let s = h.snapshot().into_iter().find(|s| s.model == "m").unwrap();
        assert_eq!(s.state, State::Ejected);
        assert!(s.retry_in_secs.unwrap() > 30);
        assert_eq!(s.ejections, 2);

        h.record_success("p", "m", Duration::from_millis(500));
        assert!(h.available("p", "m"));
    }

    #[test]
    fn permanent_and_provider_failures_eject_at_once() {
        let h = registry(3);
        h.record_failure("cf", "old", FailureKind::Permanent, "410 deprecated");
        assert!(!h.available("cf", "old"));
        assert!(h.available("cf", "new"));

        h.record_failure("local", "m", FailureKind::Provider { auth: false }, "connection refused");
        assert!(!h.available("local", "m"));
        assert!(!h.available("local", "any"), "the whole provider is out");

        // A client error is the request's fault.
        h.record_failure("ok", "m", FailureKind::Client, "400");
        h.record_failure("ok", "m", FailureKind::Client, "400");
        h.record_failure("ok", "m", FailureKind::Client, "400");
        assert!(h.available("ok", "m"));
    }

    #[test]
    fn probes_eject_and_restore_a_provider() {
        let h = registry(3);
        h.record_probe("p", Err("connection refused".into()));
        assert!(!h.available("p", "m"));
        // Still down at the next probe, after the cooldown ran out: kept out,
        // and not counted as a second ejection.
        h.lock().get_mut(&key("p", PROVIDER_WIDE)).unwrap().open_until = Some(Instant::now());
        h.record_probe("p", Err("connection refused".into()));
        assert!(!h.available("p", "m"));
        assert_eq!(h.snapshot().iter().find(|s| s.model == PROVIDER_WIDE).unwrap().ejections, 1);
        h.record_probe("p", Ok(()));
        assert!(h.available("p", "m"));

        // A good probe doesn't undo an auth ejection: the probe can't tell.
        h.record_failure("p", "m", FailureKind::Provider { auth: true }, "401");
        h.record_probe("p", Ok(()));
        assert!(!h.available("p", "m"));
    }

    #[test]
    fn disabled_routes_everything_but_still_measures() {
        let mut h = registry(1);
        h.config.enabled = false;
        h.record_failure("p", "m", FailureKind::Permanent, "410");
        assert!(h.available("p", "m"));
        assert_eq!(h.snapshot().iter().find(|s| s.model == "m").unwrap().state, State::Ejected);
    }

    #[test]
    fn weight_favours_fast_reliable_upstreams() {
        let h = registry(3);
        h.record_success("p", "fast", Duration::from_millis(400));
        h.record_success("p", "slow", Duration::from_secs(16));
        h.record_failure("p", "flaky", FailureKind::Transient, "503");
        assert!(h.weight("p", "fast") > h.weight("p", "untried"));
        assert!(h.weight("p", "untried") > h.weight("p", "slow"));
        assert!(h.weight("p", "flaky") < h.weight("p", "untried"));
    }
}
