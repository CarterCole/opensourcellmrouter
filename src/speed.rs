//! How fast a streamed reply started and ran, as the router saw it:
//!
//! - **time to first token** (`ttft_ms`): from sending the request upstream
//!   to the first token the client sees (text or a tool call). It covers
//!   everything before generation: the connection, the upstream's queue, a
//!   model load, reading the prompt.
//! - **tokens per second** (`tokens_per_sec`): output tokens after the first,
//!   over the time from the first token to the last. Generation speed alone.
//!
//! Only streamed requests are measured: a non-streamed reply arrives in one
//! piece, so the router can't see when its first token was made. Tokens per
//! second also needs the upstream to report its output token count, and a
//! stream that runs at least [`MIN_SPAN`] after its first token.
//!
//! [`crate::server`] feeds each stream's events to a [`TokenClock`]; the
//! result goes to the request log, the health registry (an average per
//! upstream) and the `router.response.*` histograms.

use std::time::{Duration, Instant};

use crate::canonical::StreamEvent;

/// The shortest time from first to last token that tokens per second is
/// worked out over. Below it, chunk timing (an upstream that buffers, a burst
/// over the network) swamps the measurement.
const MIN_SPAN: Duration = Duration::from_millis(100);

/// One streamed reply's speed. Either part is `None` when it couldn't be
/// measured (see the module docs).
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Speed {
    pub ttft_ms: Option<u64>,
    pub tokens_per_sec: Option<f64>,
}

/// When a stream's first and latest tokens arrived.
#[derive(Debug, Default, Clone, Copy)]
pub struct TokenClock {
    first: Option<Instant>,
    last: Option<Instant>,
}

impl TokenClock {
    /// Notes `event`, arriving at `at`, if it carries a token.
    pub fn note(&mut self, event: &StreamEvent, at: Instant) {
        let token = match event {
            StreamEvent::TextDelta { text } => !text.is_empty(),
            StreamEvent::ToolCallStart { .. } | StreamEvent::ToolCallDelta { .. } => true,
            StreamEvent::Done { .. } => false,
        };
        if token {
            self.first.get_or_insert(at);
            self.last = Some(at);
        }
    }

    /// The speed of a stream whose request went upstream at `sent`, given the
    /// output token count the upstream reported (0 if it didn't).
    pub fn speed(&self, sent: Instant, output_tokens: u32) -> Speed {
        let ttft_ms = self.first.map(|first| first.saturating_duration_since(sent).as_millis() as u64);
        let tokens_per_sec = match (self.first, self.last) {
            (Some(first), Some(last)) if output_tokens >= 2 => {
                let span = last.saturating_duration_since(first);
                (span >= MIN_SPAN).then(|| {
                    let rate = f64::from(output_tokens - 1) / span.as_secs_f64();
                    (rate * 10.0).round() / 10.0
                })
            }
            _ => None,
        };
        Speed { ttft_ms, tokens_per_sec }
    }
}

/// Records `speed` in the `router.response.ttft_ms` and
/// `router.response.tokens_per_sec` histograms, by `provider`, `model` (sent
/// upstream) and `requested_model`. A no-op when telemetry is disabled.
pub fn record_metrics(provider: &str, model: &str, requested_model: &str, speed: Speed) {
    let meter = opentelemetry::global::meter("opensourcellmrouter");
    let attrs = [
        opentelemetry::KeyValue::new("provider", provider.to_string()),
        opentelemetry::KeyValue::new("model", model.to_string()),
        opentelemetry::KeyValue::new("requested_model", requested_model.to_string()),
    ];
    if let Some(ms) = speed.ttft_ms {
        meter
            .f64_histogram("router.response.ttft_ms")
            .with_description("Time from sending a streamed request upstream to its first token")
            .with_boundaries(vec![
                50.0, 100.0, 250.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0, 20_000.0, 30_000.0, 60_000.0, 120_000.0,
            ])
            .build()
            .record(ms as f64, &attrs);
    }
    if let Some(rate) = speed.tokens_per_sec {
        meter
            .f64_histogram("router.response.tokens_per_sec")
            .with_description("Output tokens per second of a streamed reply, after its first token")
            .with_boundaries(vec![
                1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1_000.0,
            ])
            .build()
            .record(rate, &attrs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::{StopReason, Usage};

    fn text(s: &str) -> StreamEvent {
        StreamEvent::TextDelta { text: s.to_string() }
    }

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    #[test]
    fn first_token_and_rate_after_it() {
        let sent = Instant::now();
        let mut clock = TokenClock::default();
        clock.note(&text(""), sent + ms(100)); // an empty delta is no token
        clock.note(&text("Hello"), sent + ms(400));
        clock.note(&text(" world"), sent + ms(900));
        clock.note(&text("!"), sent + ms(1400));
        clock.note(&StreamEvent::Done { stop_reason: StopReason::EndTurn, usage: Usage::default() }, sent + ms(2000));
        // 21 tokens: 20 of them in the 1 s after the first.
        assert_eq!(clock.speed(sent, 21), Speed { ttft_ms: Some(400), tokens_per_sec: Some(20.0) });
    }

    #[test]
    fn a_tool_call_is_a_first_token() {
        let sent = Instant::now();
        let mut clock = TokenClock::default();
        clock.note(&StreamEvent::ToolCallStart { id: "c1".into(), name: "f".into() }, sent + ms(250));
        clock.note(&StreamEvent::ToolCallDelta { id: "c1".into(), partial_input: "{}".into() }, sent + ms(750));
        assert_eq!(clock.speed(sent, 6), Speed { ttft_ms: Some(250), tokens_per_sec: Some(10.0) });
    }

    #[test]
    fn rate_needs_a_token_count_and_a_long_enough_span() {
        let sent = Instant::now();
        let mut clock = TokenClock::default();
        clock.note(&text("a"), sent + ms(300));
        clock.note(&text("b"), sent + ms(350));
        // The whole reply landed within 50 ms: too short to time.
        assert_eq!(clock.speed(sent, 40), Speed { ttft_ms: Some(300), tokens_per_sec: None });
        clock.note(&text("c"), sent + ms(800));
        // The upstream didn't report usage.
        assert_eq!(clock.speed(sent, 0).tokens_per_sec, None);
        assert_eq!(clock.speed(sent, 1).tokens_per_sec, None);
        assert_eq!(clock.speed(sent, 3).tokens_per_sec, Some(4.0));
    }

    #[test]
    fn no_tokens_no_speed() {
        let sent = Instant::now();
        assert_eq!(TokenClock::default().speed(sent, 10), Speed::default());
    }
}
