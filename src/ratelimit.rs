//! Provider rate limits: budgets from config (`[providers.rate_limit]`) and
//! the limits upstreams report in their response headers, so the router
//! routes around a provider before it starts answering 429.
//!
//! Each [`crate::provider::Provider`] owns a [`Limiter`]. It counts requests,
//! tokens and provider-defined units (Cloudflare's neurons, from the
//! `cf-ai-neurons` header) per rolling minute and per UTC day, and reads:
//!
//! - `Retry-After` on a 429/503 (seconds),
//! - Anthropic's `anthropic-ratelimit-<kind>-{limit,remaining,reset}`,
//! - OpenAI's `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`,
//! - OpenRouter-style `x-ratelimit-{limit,remaining,reset}` (reset in Unix ms).
//!
//! An upstream reporting nothing left is blocked until its reset. A 429
//! without `Retry-After` blocks for [`DEFAULT_429_BLOCK`], or until the next
//! UTC day if a configured daily budget is spent.
//!
//! With `per_model = false` (the default) the budget is the provider's,
//! shared by all its models; with `true`, each model has its own.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use reqwest::header::HeaderMap;
use serde::Serialize;

use crate::config::RateLimitConfig;

/// How long a 429 that says nothing about when to retry blocks for.
const DEFAULT_429_BLOCK: Duration = Duration::from_secs(30);
const MINUTE: Duration = Duration::from_secs(60);
/// The scope key when budgets are provider-wide.
const ALL_MODELS: &str = "*";

/// What an upstream last said about one of its limits.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Observed {
    pub limit: Option<f64>,
    pub remaining: Option<f64>,
    /// Unix ms.
    pub reset_ms: Option<u64>,
}

#[derive(Debug, Default)]
struct Scope {
    minute_requests: VecDeque<Instant>,
    minute_tokens: VecDeque<(Instant, u64)>,
    day: u64,
    day_requests: u32,
    day_tokens: u64,
    day_units: f64,
    blocked_until: Option<Instant>,
    blocked_reason: Option<String>,
    /// By kind: `requests`, `tokens`, `input-tokens`, `output-tokens`.
    observed: BTreeMap<String, Observed>,
}

impl Scope {
    fn roll(&mut self, now: Instant, today: u64) {
        while self.minute_requests.front().is_some_and(|t| now.duration_since(*t) >= MINUTE) {
            self.minute_requests.pop_front();
        }
        while self.minute_tokens.front().is_some_and(|(t, _)| now.duration_since(*t) >= MINUTE) {
            self.minute_tokens.pop_front();
        }
        if self.day != today {
            self.day = today;
            self.day_requests = 0;
            self.day_tokens = 0;
            self.day_units = 0.0;
        }
        if self.blocked_until.is_some_and(|u| now >= u) {
            self.blocked_until = None;
            self.blocked_reason = None;
        }
    }

    fn block(&mut self, now: Instant, wait: Duration, reason: String) {
        let until = now + wait;
        if self.blocked_until.is_none_or(|u| u < until) {
            self.blocked_until = Some(until);
            self.blocked_reason = Some(reason);
        }
    }

    fn minute_token_sum(&self) -> u64 {
        self.minute_tokens.iter().map(|(_, n)| n).sum()
    }
}

/// A provider scope's rate-limit state, for `GET /health/upstreams`.
#[derive(Debug, Clone, Serialize)]
pub struct RateStatus {
    pub provider: String,
    /// The model, or `*` when the budget is provider-wide.
    pub scope: String,
    pub requests_last_minute: u32,
    pub requests_today: u32,
    pub tokens_last_minute: u64,
    pub tokens_today: u64,
    pub units_today: f64,
    pub limits: RateLimitConfig,
    /// What the upstream's headers last said, by kind.
    pub observed: BTreeMap<String, Observed>,
    pub blocked: bool,
    pub retry_in_secs: Option<u64>,
    pub reason: Option<String>,
}

pub struct Limiter {
    provider: String,
    config: RateLimitConfig,
    scopes: Mutex<BTreeMap<String, Scope>>,
    /// Holds on single models from a bare 429 — one with no rate-limit
    /// headers and no spent budget behind it, which says that model is busy
    /// (an aggregator's "provider overloaded"), not that the account is out.
    model_holds: Mutex<BTreeMap<String, (Instant, String)>>,
}

fn unix_now() -> Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

fn utc_day() -> u64 {
    unix_now().as_secs() / 86_400
}

fn until_next_utc_day() -> Duration {
    let now = unix_now();
    Duration::from_secs((now.as_secs() / 86_400 + 1) * 86_400).saturating_sub(now)
}

/// Wait from now until Unix time `ms`.
fn until_unix_ms(ms: u64) -> Duration {
    Duration::from_millis(ms).saturating_sub(unix_now())
}

impl Limiter {
    pub fn new(provider: &str, config: RateLimitConfig) -> Self {
        Limiter {
            provider: provider.to_string(),
            config,
            scopes: Mutex::new(BTreeMap::new()),
            model_holds: Mutex::new(BTreeMap::new()),
        }
    }

    fn scope_key<'a>(&self, model: &'a str) -> &'a str {
        if self.config.per_model { model } else { ALL_MODELS }
    }

    fn with_scope<T>(&self, model: &str, f: impl FnOnce(&mut Scope, Instant) -> T) -> T {
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        let scope = scopes.entry(self.scope_key(model).to_string()).or_default();
        let now = Instant::now();
        scope.roll(now, utc_day());
        f(scope, now)
    }

    /// Counts a request about to be sent to `model`.
    pub fn note_request(&self, model: &str) {
        self.with_scope(model, |s, now| {
            s.minute_requests.push_back(now);
            s.day_requests += 1;
        });
    }

    /// Counts the tokens a finished request to `model` used.
    pub fn note_tokens(&self, model: &str, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.with_scope(model, |s, now| {
            s.minute_tokens.push_back((now, tokens));
            s.day_tokens += tokens;
        });
    }

    /// Reads an upstream reply's rate-limit headers (see the module docs).
    pub fn observe(&self, model: &str, status: u16, headers: &HeaderMap) {
        let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).map(str::trim);
        let num = |name: &str| header(name).and_then(|v| v.parse::<f64>().ok());
        let units_header = self.config.units_header.clone();
        let day_units_cap = self.config.units_per_day;
        let has_daily_budget = self.config.requests_per_day.is_some() || self.config.tokens_per_day.is_some();
        let provider = self.provider.clone();
        let per_model = self.config.per_model;

        let model_hold = self.with_scope(model, |s, now| -> Option<(Duration, String)> {
            let observed_before = s.observed.len();
            let mut saw_headers = false;
            if let Some(units) = units_header.as_deref().and_then(num) {
                s.day_units += units;
            }

            // Anthropic: anthropic-ratelimit-<kind>-{limit,remaining,reset}.
            for kind in ["requests", "tokens", "input-tokens", "output-tokens"] {
                let p = format!("anthropic-ratelimit-{kind}");
                let limit = num(&format!("{p}-limit"));
                let remaining = num(&format!("{p}-remaining"));
                if limit.is_some() || remaining.is_some() {
                    saw_headers = true;
                    let reset_ms = header(&format!("{p}-reset")).and_then(parse_rfc3339_ms);
                    s.observed.insert(kind.to_string(), Observed { limit, remaining, reset_ms });
                }
            }
            // OpenAI: x-ratelimit-{limit,remaining,reset}-{requests,tokens}.
            for kind in ["requests", "tokens"] {
                let limit = num(&format!("x-ratelimit-limit-{kind}"));
                let remaining = num(&format!("x-ratelimit-remaining-{kind}"));
                if limit.is_some() || remaining.is_some() {
                    saw_headers = true;
                    let reset_ms = header(&format!("x-ratelimit-reset-{kind}"))
                        .and_then(parse_go_duration)
                        .map(|d| (unix_now() + d).as_millis() as u64);
                    s.observed.insert(kind.to_string(), Observed { limit, remaining, reset_ms });
                }
            }
            // OpenRouter-style: x-ratelimit-{limit,remaining,reset}, reset in Unix ms.
            if let (limit, Some(remaining)) = (num("x-ratelimit-limit"), num("x-ratelimit-remaining")) {
                saw_headers = true;
                let reset_ms = num("x-ratelimit-reset").map(|v| v as u64);
                s.observed.insert("requests".to_string(), Observed { limit, remaining: Some(remaining), reset_ms });
            }

            // Anything reported as used up blocks until its reset.
            let exhausted: Vec<(String, u64)> = s
                .observed
                .iter()
                .filter(|(_, o)| o.remaining.is_some_and(|r| r <= 0.0))
                .filter_map(|(k, o)| o.reset_ms.map(|r| (k.clone(), r)))
                .collect();
            for (kind, reset_ms) in exhausted {
                let wait = until_unix_ms(reset_ms);
                if !wait.is_zero() {
                    s.block(now, wait, format!("upstream reports no {kind} left"));
                }
            }

            if let Some(cap) = day_units_cap
                && s.day_units >= cap
            {
                s.block(now, until_next_utc_day(), format!("daily units ({cap}) used"));
            }

            let retry_after = num("retry-after").map(Duration::from_secs_f64);
            if status == 503 && retry_after.is_none() {
                return None;
            }
            if status != 429 && status != 503 {
                return None;
            }
            let _ = observed_before;
            // A configured daily budget that's now spent (as the upstream
            // sees it): hold off until the next UTC day.
            let day_spent = has_daily_budget
                && s.day_requests > 0
                && s.observed.values().all(|o| o.remaining.is_none_or(|r| r <= 0.0));
            let wait = retry_after.unwrap_or(if day_spent {
                until_next_utc_day().min(DEFAULT_429_BLOCK * 120)
            } else {
                DEFAULT_429_BLOCK
            });
            let reason = format!("upstream answered {status}");
            if per_model || saw_headers || day_spent {
                tracing::warn!("provider '{provider}' rate-limited ({status}); holding off for {}s", wait.as_secs());
                s.block(now, wait, reason);
                None
            } else {
                Some((wait, reason))
            }
        });

        if let Some((wait, reason)) = model_hold {
            tracing::warn!(
                "provider '{}' answered model '{model}' with a bare 429; holding that model off for {}s",
                self.provider,
                wait.as_secs()
            );
            let until = Instant::now() + wait;
            let mut holds = self.model_holds.lock().unwrap_or_else(|e| e.into_inner());
            let entry = holds.entry(model.to_string()).or_insert((until, reason.clone()));
            if entry.0 < until {
                *entry = (until, reason);
            }
        }
    }

    /// How long `model` is held off by a bare 429, if it is.
    fn model_hold(&self, model: &str) -> Option<Duration> {
        let now = Instant::now();
        let mut holds = self.model_holds.lock().unwrap_or_else(|e| e.into_inner());
        holds.retain(|_, (until, _)| *until > now);
        holds.get(model).map(|(until, _)| *until - now)
    }

    /// `Ok` if a request to `model` is within every budget now, else how long
    /// until it would be.
    pub fn check(&self, model: &str) -> Result<(), Duration> {
        let c = self.config.clone();
        let held = self.model_hold(model).unwrap_or_default();
        self.with_scope(model, |s, now| {
            let mut wait = held;
            if let Some(until) = s.blocked_until {
                wait = wait.max(until - now);
            }
            if let Some(rpm) = c.requests_per_minute
                && s.minute_requests.len() as u32 >= rpm.max(1)
                && let Some(oldest) = s.minute_requests.front()
            {
                wait = wait.max(MINUTE.saturating_sub(now.duration_since(*oldest)));
            }
            if let Some(tpm) = c.tokens_per_minute
                && s.minute_token_sum() >= tpm
                && let Some((oldest, _)) = s.minute_tokens.front()
            {
                wait = wait.max(MINUTE.saturating_sub(now.duration_since(*oldest)));
            }
            let day_spent = c.requests_per_day.is_some_and(|l| s.day_requests >= l)
                || c.tokens_per_day.is_some_and(|l| s.day_tokens >= l)
                || c.units_per_day.is_some_and(|l| s.day_units >= l);
            if day_spent {
                wait = wait.max(until_next_utc_day());
            }
            if wait.is_zero() { Ok(()) } else { Err(wait.max(Duration::from_secs(1))) }
        })
    }

    pub fn snapshot(&self) -> Vec<RateStatus> {
        let today = utc_day();
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        if scopes.is_empty() && self.config.is_set() {
            scopes.insert(ALL_MODELS.to_string(), Scope::default());
        }
        let now = Instant::now();
        let holds: Vec<(String, Instant, String)> = {
            let mut h = self.model_holds.lock().unwrap_or_else(|e| e.into_inner());
            h.retain(|_, (until, _)| *until > now);
            h.iter().map(|(m, (u, r))| (m.clone(), *u, r.clone())).collect()
        };
        let held_models = holds.into_iter().map(|(model, until, reason)| RateStatus {
            provider: self.provider.clone(),
            scope: model,
            requests_last_minute: 0,
            requests_today: 0,
            tokens_last_minute: 0,
            tokens_today: 0,
            units_today: 0.0,
            limits: RateLimitConfig::default(),
            observed: BTreeMap::new(),
            blocked: true,
            retry_in_secs: Some((until - now).as_secs()),
            reason: Some(reason),
        });
        let mut out: Vec<RateStatus> = scopes
            .iter_mut()
            .map(|(scope_name, s)| {
                s.roll(now, today);
                RateStatus {
                    provider: self.provider.clone(),
                    scope: scope_name.clone(),
                    requests_last_minute: s.minute_requests.len() as u32,
                    requests_today: s.day_requests,
                    tokens_last_minute: s.minute_token_sum(),
                    tokens_today: s.day_tokens,
                    units_today: s.day_units,
                    limits: self.config.clone(),
                    observed: s.observed.clone(),
                    blocked: s.blocked_until.is_some(),
                    retry_in_secs: s.blocked_until.map(|u| (u - now).as_secs()),
                    reason: s.blocked_reason.clone(),
                }
            })
            .collect();
        out.extend(held_models);
        out
    }
}

/// `2026-11-23T03:16:05Z` (or with fractional seconds / `+00:00`) → Unix ms.
fn parse_rfc3339_ms(s: &str) -> Option<u64> {
    let (date, time) = s.split_once('T')?;
    let mut d = date.split('-').map(|p| p.parse::<i64>().ok());
    let (y, m, day) = (d.next()??, d.next()??, d.next()??);
    let time = time.trim_end_matches('Z');
    let time = time.split(['+']).next()?;
    let mut t = time.split(':');
    let (h, min) = (t.next()?.parse::<i64>().ok()?, t.next()?.parse::<i64>().ok()?);
    let sec: f64 = t.next()?.parse().ok()?;
    // Days from civil (Howard Hinnant's algorithm).
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let ms = (days * 86_400 + h * 3600 + min * 60) as f64 * 1000.0 + sec * 1000.0;
    (ms >= 0.0).then_some(ms as u64)
}

/// OpenAI's reset format, Go-style durations: `1s`, `6m0s`, `20ms`, `1h2m3.5s`.
fn parse_go_duration(s: &str) -> Option<Duration> {
    let mut total = 0.0;
    let mut num = String::new();
    let mut chars = s.chars().peekable();
    let mut any = false;
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() || c == '.' {
            num.push(c);
            continue;
        }
        let n: f64 = num.parse().ok()?;
        num.clear();
        let unit = match c {
            'h' => 3600.0,
            'm' if chars.peek() == Some(&'s') => {
                chars.next();
                0.001
            }
            'm' => 60.0,
            's' => 1.0,
            _ => return None,
        };
        total += n * unit;
        any = true;
    }
    if !num.is_empty() {
        return None;
    }
    any.then(|| Duration::from_secs_f64(total))
}

/// Registers gauges reporting every provider's limiter on each metrics
/// export: `router.ratelimit.used` and `router.ratelimit.limit` (by
/// `provider`, `scope`, `window` = `requests_per_minute`, `requests_per_day`,
/// `tokens_per_minute`, `tokens_per_day`, `units_per_day`),
/// `router.ratelimit.remaining` (what the upstream reported, by `kind`), and
/// `router.ratelimit.blocked` (1 while held off).
pub fn register_gauges(router: std::sync::Arc<crate::router::ModelRouter>) {
    use opentelemetry::KeyValue;
    let meter = opentelemetry::global::meter("opensourcellmrouter");
    let snap = move || router.providers().flat_map(|p| p.limits().snapshot()).collect::<Vec<_>>();
    let s1 = snap.clone();
    let _ = meter
        .f64_observable_gauge("router.ratelimit.used")
        .with_description("Requests/tokens/units used in the window")
        .with_callback(move |obs| {
            for s in s1() {
                let attrs = |w: &'static str| {
                    [
                        KeyValue::new("provider", s.provider.clone()),
                        KeyValue::new("scope", s.scope.clone()),
                        KeyValue::new("window", w),
                    ]
                };
                obs.observe(s.requests_last_minute as f64, &attrs("requests_per_minute"));
                obs.observe(s.requests_today as f64, &attrs("requests_per_day"));
                obs.observe(s.tokens_last_minute as f64, &attrs("tokens_per_minute"));
                obs.observe(s.tokens_today as f64, &attrs("tokens_per_day"));
                obs.observe(s.units_today, &attrs("units_per_day"));
            }
        })
        .build();
    let s2 = snap.clone();
    let _ = meter
        .f64_observable_gauge("router.ratelimit.limit")
        .with_description("Configured budget for the window")
        .with_callback(move |obs| {
            for s in s2() {
                let l = &s.limits;
                for (w, v) in [
                    ("requests_per_minute", l.requests_per_minute.map(f64::from)),
                    ("requests_per_day", l.requests_per_day.map(f64::from)),
                    ("tokens_per_minute", l.tokens_per_minute.map(|v| v as f64)),
                    ("tokens_per_day", l.tokens_per_day.map(|v| v as f64)),
                    ("units_per_day", l.units_per_day),
                ] {
                    if let Some(v) = v {
                        obs.observe(
                            v,
                            &[
                                KeyValue::new("provider", s.provider.clone()),
                                KeyValue::new("scope", s.scope.clone()),
                                KeyValue::new("window", w),
                            ],
                        );
                    }
                }
            }
        })
        .build();
    let s3 = snap.clone();
    let _ = meter
        .f64_observable_gauge("router.ratelimit.remaining")
        .with_description("Remaining budget the upstream last reported, by kind")
        .with_callback(move |obs| {
            for s in s3() {
                for (kind, o) in &s.observed {
                    if let Some(r) = o.remaining {
                        obs.observe(
                            r,
                            &[
                                KeyValue::new("provider", s.provider.clone()),
                                KeyValue::new("scope", s.scope.clone()),
                                KeyValue::new("kind", kind.clone()),
                            ],
                        );
                    }
                }
            }
        })
        .build();
    let _ = meter
        .u64_observable_gauge("router.ratelimit.blocked")
        .with_description("1 while the router holds off a provider (scope) for its rate limit")
        .with_callback(move |obs| {
            for s in snap() {
                obs.observe(
                    u64::from(s.blocked),
                    &[KeyValue::new("provider", s.provider.clone()), KeyValue::new("scope", s.scope.clone())],
                );
            }
        })
        .build();
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::header::{HeaderName, HeaderValue};

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
        }
        h
    }

    fn limiter(config: RateLimitConfig) -> Limiter {
        Limiter::new("p", config)
    }

    #[test]
    fn enforces_requests_per_minute_and_day() {
        let l = limiter(RateLimitConfig { requests_per_minute: Some(2), ..Default::default() });
        l.note_request("a");
        assert!(l.check("b").is_ok());
        l.note_request("b");
        let wait = l.check("a").unwrap_err();
        assert!(wait <= MINUTE && wait > Duration::from_secs(55), "{wait:?}");

        let l = limiter(RateLimitConfig { requests_per_day: Some(1), ..Default::default() });
        l.note_request("a");
        assert!(l.check("a").unwrap_err() <= Duration::from_secs(86_400));
    }

    #[test]
    fn per_model_budgets_are_separate() {
        let l = limiter(RateLimitConfig { requests_per_minute: Some(1), per_model: true, ..Default::default() });
        l.note_request("a");
        assert!(l.check("a").is_err());
        assert!(l.check("b").is_ok());
    }

    #[test]
    fn tokens_and_units_budgets() {
        let l = limiter(RateLimitConfig { tokens_per_minute: Some(100), ..Default::default() });
        l.note_tokens("a", 60);
        assert!(l.check("a").is_ok());
        l.note_tokens("a", 60);
        assert!(l.check("a").is_err());

        let l = limiter(RateLimitConfig {
            units_per_day: Some(1.0),
            units_header: Some("cf-ai-neurons".into()),
            ..Default::default()
        });
        l.observe("m", 200, &headers(&[("cf-ai-neurons", "0.6")]));
        assert!(l.check("m").is_ok());
        l.observe("m", 200, &headers(&[("cf-ai-neurons", "0.6")]));
        assert!(l.check("m").is_err());
        assert!((l.snapshot()[0].units_today - 1.2).abs() < 1e-9);
    }

    #[test]
    fn follows_retry_after_and_exhausted_headers() {
        let l = limiter(RateLimitConfig::default());
        l.observe("m", 429, &headers(&[("retry-after", "7")]));
        let wait = l.check("m").unwrap_err();
        assert!(wait <= Duration::from_secs(7) && wait >= Duration::from_secs(6), "{wait:?}");

        let l = limiter(RateLimitConfig::default());
        let reset = (unix_now() + Duration::from_secs(40)).as_millis().to_string();
        l.observe(
            "m",
            200,
            &headers(&[("x-ratelimit-limit", "20"), ("x-ratelimit-remaining", "0"), ("x-ratelimit-reset", &reset)]),
        );
        assert!(l.check("m").unwrap_err() > Duration::from_secs(35));

        // Anthropic with budget left: recorded, not blocked.
        let l = limiter(RateLimitConfig::default());
        l.observe(
            "m",
            200,
            &headers(&[
                ("anthropic-ratelimit-requests-limit", "1000"),
                ("anthropic-ratelimit-requests-remaining", "999"),
                ("anthropic-ratelimit-requests-reset", "2026-11-23T03:16:05Z"),
            ]),
        );
        assert!(l.check("m").is_ok());
        let snap = l.snapshot();
        let o = &snap[0].observed["requests"];
        assert_eq!((o.limit, o.remaining), (Some(1000.0), Some(999.0)));
        assert_eq!(o.reset_ms, Some(1_795_403_765_000));
    }

    #[test]
    fn a_bare_429_holds_only_that_model() {
        let l = limiter(RateLimitConfig::default());
        l.observe("busy", 429, &headers(&[]));
        assert!(l.check("busy").is_err());
        assert!(l.check("other").is_ok(), "the provider's other models stay routable");
        let snap = l.snapshot();
        assert!(snap.iter().any(|s| s.scope == "busy" && s.blocked));

        // With rate-limit headers it's the account: everything waits.
        let l = limiter(RateLimitConfig::default());
        l.observe(
            "busy",
            429,
            &headers(&[("x-ratelimit-limit", "20"), ("x-ratelimit-remaining", "0"), ("retry-after", "5")]),
        );
        assert!(l.check("other").is_err());
    }

    #[test]
    fn parses_reset_formats() {
        assert_eq!(parse_rfc3339_ms("1970-01-01T00:00:01Z"), Some(1000));
        assert_eq!(parse_rfc3339_ms("2026-11-23T03:16:05.5Z"), Some(1_795_403_765_500));
        assert_eq!(parse_go_duration("6m0s"), Some(Duration::from_secs(360)));
        assert_eq!(parse_go_duration("20ms"), Some(Duration::from_millis(20)));
        assert_eq!(parse_go_duration("1h2m3.5s"), Some(Duration::from_secs_f64(3723.5)));
        assert_eq!(parse_go_duration("abc"), None);
    }
}
