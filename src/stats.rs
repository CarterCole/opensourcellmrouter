//! Spend and latency over recent requests, for the dashboard's cost and
//! latency views (`GET /dashboard/stats`).
//!
//! [`RequestStats`] keeps one small [`Sample`] per finished request — when it
//! finished, where it went, how long it took, what it cost — for the last
//! [`RETAIN_MS`] (at most [`MAX_SAMPLES`]). `server::broadcast` records every
//! `Complete` event, and at startup the store is filled from the request log
//! (`[logging] path`) so the views survive a restart. Without the log they
//! start empty and cover what the router has served since it started.
//!
//! Costs come from `ModelRouter::request_cost`, the same price table that
//! backs key budgets (see `crate::spend`); the log itself carries usage, not
//! cost, so a seeded request is priced at today's prices.

use std::collections::{BTreeMap, VecDeque};
use std::io::BufRead;
use std::sync::Mutex;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::canonical::Usage;

/// How far back samples are kept: the longest window the dashboard offers.
pub const RETAIN_MS: u64 = 7 * 86_400_000;
/// At most this many samples are kept, newest first to stay.
pub const MAX_SAMPLES: usize = 500_000;

/// The windows `GET /dashboard/stats?window=` accepts, with the width of a
/// bucket in each one's time series.
const WINDOWS: &[(&str, u64, u64)] = &[
    ("1h", 3_600_000, 60_000),
    ("6h", 6 * 3_600_000, 10 * 60_000),
    ("24h", 86_400_000, 30 * 60_000),
    ("7d", 7 * 86_400_000, 4 * 3_600_000),
];

/// One finished request.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub ts_ms: u64,
    pub provider: String,
    pub model: String,
    pub duration_ms: u64,
    pub ttft_ms: Option<u64>,
    pub cost_usd: f64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub error: bool,
}

/// The fields of a request-log line ([`crate::logging::LogEntry`]) that a
/// [`Sample`] needs. Everything else on the line is ignored.
#[derive(Deserialize)]
struct LogLine {
    #[serde(rename = "type")]
    kind: String,
    ts_ms: u64,
    #[serde(default)]
    provider: String,
    #[serde(default)]
    sent_model: String,
    #[serde(default)]
    duration_ms: u64,
    #[serde(default)]
    ttft_ms: Option<u64>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    usage: Option<Usage>,
    #[serde(default)]
    response: Option<LogResponse>,
}

#[derive(Deserialize)]
struct LogResponse {
    usage: Usage,
}

impl Sample {
    /// A sample from a finished request: `usage` is the streamed usage or
    /// the response's, and `cost` prices it.
    pub fn new(entry: &crate::logging::LogEntry, cost: impl Fn(&str, &str, &Usage) -> f64) -> Sample {
        let usage = entry.usage.as_ref().or(entry.response.as_ref().map(|r| &r.usage));
        Sample {
            ts_ms: entry.ts_ms,
            provider: entry.provider.clone(),
            model: entry.sent_model.clone(),
            duration_ms: entry.duration_ms,
            ttft_ms: entry.ttft_ms,
            cost_usd: usage.map_or(0.0, |u| cost(&entry.provider, &entry.sent_model, u)),
            input_tokens: usage.map_or(0, |u| u64::from(u.input_tokens)),
            output_tokens: usage.map_or(0, |u| u64::from(u.output_tokens)),
            error: entry.error.is_some(),
        }
    }

    /// A sample from one line of the request log, if it is a `complete` event.
    fn from_log_line(line: &str, cost: &impl Fn(&str, &str, &Usage) -> f64) -> Option<Sample> {
        let line: LogLine = serde_json::from_str(line).ok()?;
        if line.kind != "complete" {
            return None;
        }
        let usage = line.usage.or(line.response.map(|r| r.usage));
        Some(Sample {
            ts_ms: line.ts_ms,
            cost_usd: usage.as_ref().map_or(0.0, |u| cost(&line.provider, &line.sent_model, u)),
            input_tokens: usage.as_ref().map_or(0, |u| u64::from(u.input_tokens)),
            output_tokens: usage.as_ref().map_or(0, |u| u64::from(u.output_tokens)),
            provider: line.provider,
            model: line.sent_model,
            duration_ms: line.duration_ms,
            ttft_ms: line.ttft_ms,
            error: line.error.is_some(),
        })
    }
}

/// Recent [`Sample`]s, oldest first.
#[derive(Default)]
pub struct RequestStats {
    samples: Mutex<VecDeque<Sample>>,
}

impl RequestStats {
    pub fn record(&self, sample: Sample) {
        let mut samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        let ts = sample.ts_ms;
        samples.push_back(sample);
        prune(&mut samples, ts);
    }

    /// Adds the `complete` events in the request log at `path` from the last
    /// [`RETAIN_MS`] before `now_ms`, ahead of anything recorded since. Lines
    /// at or after `now_ms` are left out: pass the time the router started,
    /// and the requests it has served since (which [`Self::record`] has, and
    /// the log may also have by now) aren't counted twice. A
    /// missing log adds nothing; unreadable lines are skipped. Returns how
    /// many requests were added.
    pub fn seed_from_log(
        &self,
        path: &std::path::Path,
        now_ms: u64,
        cost: impl Fn(&str, &str, &Usage) -> f64,
    ) -> std::io::Result<usize> {
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(err) => return Err(err),
        };
        let since = now_ms.saturating_sub(RETAIN_MS);
        let mut seeded: VecDeque<Sample> = VecDeque::new();
        for line in std::io::BufReader::new(file).lines() {
            let Ok(line) = line else { continue };
            if let Some(sample) = Sample::from_log_line(&line, &cost)
                && (since..now_ms).contains(&sample.ts_ms)
            {
                seeded.push_back(sample);
                if seeded.len() > MAX_SAMPLES {
                    seeded.pop_front();
                }
            }
        }
        let added = seeded.len();
        let mut samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        seeded.extend(samples.drain(..));
        seeded.make_contiguous().sort_by_key(|s| s.ts_ms);
        *samples = seeded;
        prune(&mut samples, now_ms);
        Ok(added)
    }

    /// The window `name` (`1h`, `6h`, `24h` or `7d`) ending at `now_ms`:
    /// totals, a time series of spend and latency, and a row per provider
    /// and model. `None` for a window it doesn't offer.
    pub fn summary(&self, name: &str, now_ms: u64) -> Option<Value> {
        let &(name, window_ms, bucket_ms) = WINDOWS.iter().find(|(n, ..)| *n == name)?;
        // Buckets line up on multiples of their width, the last one holding now.
        let end = (now_ms / bucket_ms + 1) * bucket_ms;
        let start = end - window_ms;
        let buckets = (window_ms / bucket_ms) as usize;

        let samples = self.samples.lock().unwrap_or_else(|e| e.into_inner());
        let in_window: Vec<&Sample> = samples.iter().filter(|s| s.ts_ms >= start && s.ts_ms < end).collect();

        let mut series: Vec<Group> = (0..buckets).map(|_| Group::default()).collect();
        let mut series_by_provider: Vec<BTreeMap<&str, f64>> = vec![BTreeMap::new(); buckets];
        let mut upstreams: BTreeMap<(&str, &str), Group> = BTreeMap::new();
        let mut providers: BTreeMap<&str, f64> = BTreeMap::new();
        let mut total = Group::default();
        for s in &in_window {
            let i = ((s.ts_ms - start) / bucket_ms) as usize;
            series[i].add(s);
            *series_by_provider[i].entry(&s.provider).or_default() += s.cost_usd;
            upstreams.entry((&s.provider, &s.model)).or_default().add(s);
            *providers.entry(&s.provider).or_default() += s.cost_usd;
            total.add(s);
        }

        let series: Vec<Value> = series
            .into_iter()
            .zip(series_by_provider)
            .enumerate()
            .map(|(i, (group, by_provider))| {
                let mut v = group.into_json();
                v["start_ms"] = json!(start + i as u64 * bucket_ms);
                v["cost_by_provider"] = json!(by_provider);
                v
            })
            .collect();
        let mut upstreams: Vec<Value> = upstreams
            .into_iter()
            .map(|((provider, model), group)| {
                let mut v = group.into_json();
                v["provider"] = json!(provider);
                v["model"] = json!(model);
                v
            })
            .collect();
        upstreams.sort_by(|a, b| {
            let key = |v: &Value| (v["cost_usd"].as_f64().unwrap_or(0.0), v["requests"].as_u64().unwrap_or(0));
            let (a, b) = (key(a), key(b));
            b.0.total_cmp(&a.0).then(b.1.cmp(&a.1))
        });
        // Providers by spend, most first, for a stable color order.
        let mut providers: Vec<(&str, f64)> = providers.into_iter().collect();
        providers.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));

        Some(json!({
            "window": name,
            "start_ms": start,
            "end_ms": end,
            "bucket_ms": bucket_ms,
            "totals": total.into_json(),
            "providers": providers.into_iter().map(|(p, _)| p).collect::<Vec<_>>(),
            "series": series,
            "upstreams": upstreams,
        }))
    }
}

/// Drops samples older than [`RETAIN_MS`] before `now_ms`, and the oldest
/// past [`MAX_SAMPLES`].
fn prune(samples: &mut VecDeque<Sample>, now_ms: u64) {
    let since = now_ms.saturating_sub(RETAIN_MS);
    while samples.front().is_some_and(|s| s.ts_ms < since) || samples.len() > MAX_SAMPLES {
        samples.pop_front();
    }
}

/// Requests added up: counts, spend, tokens, and the latencies of those
/// that succeeded (a failure's duration says little about the upstream's
/// speed: it may be a refused connection or a timeout).
#[derive(Default)]
struct Group {
    requests: u64,
    errors: u64,
    cost_usd: f64,
    input_tokens: u64,
    output_tokens: u64,
    durations: Vec<u64>,
    ttfts: Vec<u64>,
}

impl Group {
    fn add(&mut self, s: &Sample) {
        self.requests += 1;
        self.cost_usd += s.cost_usd;
        self.input_tokens += s.input_tokens;
        self.output_tokens += s.output_tokens;
        if s.error {
            self.errors += 1;
            return;
        }
        self.durations.push(s.duration_ms);
        if let Some(t) = s.ttft_ms {
            self.ttfts.push(t);
        }
    }

    fn into_json(mut self) -> Value {
        self.durations.sort_unstable();
        self.ttfts.sort_unstable();
        json!({
            "requests": self.requests,
            "errors": self.errors,
            "cost_usd": self.cost_usd,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_p50_ms": percentile(&self.durations, 50),
            "latency_p95_ms": percentile(&self.durations, 95),
            "ttft_p50_ms": percentile(&self.ttfts, 50),
            "ttft_p95_ms": percentile(&self.ttfts, 95),
        })
    }
}

/// The nearest-rank `p`th percentile of `sorted`; `None` when it's empty.
fn percentile(sorted: &[u64], p: u64) -> Option<u64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = (p * sorted.len() as u64).div_ceil(100).max(1) as usize;
    Some(sorted[rank - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(ts_ms: u64, provider: &str, model: &str, duration_ms: u64, cost_usd: f64) -> Sample {
        Sample {
            ts_ms,
            provider: provider.to_string(),
            model: model.to_string(),
            duration_ms,
            ttft_ms: None,
            cost_usd,
            input_tokens: 10,
            output_tokens: 5,
            error: false,
        }
    }

    #[test]
    fn percentiles_are_nearest_rank() {
        let values: Vec<u64> = (1..=100).collect();
        assert_eq!(percentile(&values, 50), Some(50));
        assert_eq!(percentile(&values, 95), Some(95));
        assert_eq!(percentile(&[7], 95), Some(7));
        assert_eq!(percentile(&[1, 2], 50), Some(1));
        assert_eq!(percentile(&[], 50), None);
    }

    #[test]
    fn summary_adds_up_spend_and_latency_per_provider_and_model() {
        let stats = RequestStats::default();
        // Late in a minute, so the last bucket holds every request below.
        let now = 10 * 86_400_000 + 59_999;
        for i in 1..=20 {
            stats.record(sample(now - i * 1000, "openai", "gpt", i * 10, 0.01));
        }
        stats.record(sample(now - 5000, "anthropic", "claude", 900, 0.5));
        let mut failed = sample(now - 4000, "anthropic", "claude", 30_000, 0.0);
        failed.error = true;
        stats.record(failed);
        // Outside the hour.
        stats.record(sample(now - 2 * 3_600_000, "openai", "gpt", 5, 100.0));

        let s = stats.summary("1h", now).unwrap();
        assert_eq!(s["totals"]["requests"], 22);
        assert_eq!(s["totals"]["errors"], 1);
        assert!((s["totals"]["cost_usd"].as_f64().unwrap() - 0.7).abs() < 1e-9);
        assert_eq!(s["providers"], json!(["anthropic", "openai"]));
        assert_eq!(s["series"].as_array().unwrap().len(), 60);
        let last = s["series"].as_array().unwrap().last().unwrap();
        assert_eq!(last["requests"], 22);
        assert!((last["cost_by_provider"]["openai"].as_f64().unwrap() - 0.2).abs() < 1e-9);

        let ups = s["upstreams"].as_array().unwrap();
        assert_eq!(ups[0]["provider"], "anthropic");
        // The failure counts as a request, but not toward latency.
        assert_eq!(ups[0]["requests"], 2);
        assert_eq!(ups[0]["latency_p95_ms"], 900);
        assert_eq!(ups[1]["model"], "gpt");
        assert_eq!(ups[1]["latency_p50_ms"], 100);
        assert_eq!(ups[1]["latency_p95_ms"], 190);
        assert_eq!(ups[1]["ttft_p50_ms"], Value::Null);

        assert!(stats.summary("2h", now).is_none());
    }

    #[test]
    fn old_samples_are_dropped() {
        let stats = RequestStats::default();
        stats.record(sample(1000, "p", "m", 1, 1.0));
        stats.record(sample(1000 + RETAIN_MS + 1, "p", "m", 1, 1.0));
        assert_eq!(stats.samples.lock().unwrap().len(), 1);
    }

    #[test]
    fn seeds_from_the_request_log() {
        let dir = std::env::temp_dir().join(format!("stats-seed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("requests.jsonl");
        let now = 30 * 86_400_000u64;
        let lines = [
            // Streamed: usage on the entry.
            json!({"type": "complete", "id": 1, "ts_ms": now - 60_000, "provider": "a", "requested_model": "m",
                   "sent_model": "m", "duration_ms": 1200, "ttft_ms": 300, "tags": [], "plugins": [],
                   "messages": [], "response": null, "error": null,
                   "usage": {"input_tokens": 1000, "output_tokens": 500}}),
            // Not streamed: usage in the response.
            json!({"type": "complete", "id": 2, "ts_ms": now - 30_000, "provider": "b", "requested_model": "m",
                   "sent_model": "n", "duration_ms": 400, "tags": [], "plugins": [], "messages": [],
                   "response": {"id": "r", "model": "n", "content": "hi", "stop_reason": "end_turn",
                                "usage": {"input_tokens": 2000, "output_tokens": 0}},
                   "error": null}),
            // Too old to keep.
            json!({"type": "complete", "id": 3, "ts_ms": now - RETAIN_MS - 1, "provider": "a",
                   "sent_model": "m", "duration_ms": 1}),
        ];
        let mut text: String = lines.iter().map(|l| l.to_string() + "\n").collect();
        text.push_str("not json\n");
        std::fs::write(&path, text).unwrap();

        let stats = RequestStats::default();
        stats.record(sample(now - 1000, "live", "m", 10, 0.0));
        // $1 per 1M tokens, in or out.
        let cost = |_: &str, _: &str, u: &Usage| f64::from(u.input_tokens + u.output_tokens) / 1e6;
        assert_eq!(stats.seed_from_log(&path, now, cost).unwrap(), 2);
        let samples = stats.samples.lock().unwrap();
        let providers: Vec<&str> = samples.iter().map(|s| s.provider.as_str()).collect();
        assert_eq!(providers, ["a", "b", "live"]);
        assert_eq!(samples[0].ttft_ms, Some(300));
        assert!((samples[0].cost_usd - 0.0015).abs() < 1e-12);
        assert_eq!(samples[1].input_tokens, 2000);
        drop(samples);

        assert_eq!(stats.seed_from_log(&dir.join("missing.jsonl"), now, cost).unwrap(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
